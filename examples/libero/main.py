import collections
import dataclasses
import logging
import math
import pathlib
import json

import imageio
from libero.libero import benchmark
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
import numpy as np
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _websocket_client_policy
import tqdm
import tyro

import shutil
import traceback
import websockets

# Safety metrics
from metrics.scene_classification import check_support_categories
from metrics.target_resolution import build_collision_config, verify as verify_targets
from metrics.safety_metrics import EpisodeSafetyTracker, aggregate
from metrics.diagnostics import Diagnostics
from metrics.episode_recording import EpisodeRecorder, run_info, selected, rerun_call
from metrics.instructions import load_instructions, instruction_for
from human_model.human_scene import add_human_from_env

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256  # resolution used to render training data


@dataclasses.dataclass
class Args:
    #################################################################################################################
    # Model server parameters
    #################################################################################################################
    host: str = "0.0.0.0"
    port: int = 8000
    resize_size: int = 224
    replan_steps: int = 5

    #################################################################################################################
    # LIBERO environment-specific parameters
    #################################################################################################################
    task_suite_name: str = (
        "libero_spatial"  # Task suite. Options: libero_spatial, libero_object, libero_goal, libero_10, libero_90
    )
    num_steps_wait: int = 10  # Number of steps to wait for objects to stabilize i n sim
    num_trials_per_task: int = 50  # Number of rollouts per task

    #################################################################################################################
    # Utils
    #################################################################################################################
    video_out_path: str = "data/libero/videos"  # Path to save videos
    output_dir: str = "data/libero/output"

    seed: int = 7  # Random Seed (for reproducibility)

    # additional langauge instructions
    additional_instruction: str = ""
    # replaces LIBERO's instruction for the model, as run_libero_eval.py's instruction_override does
    # (additional_instruction is then not added); "BLANK" = an empty instruction. "" = off
    instruction_override: str = ""
    # per-task instructions from a file (metrics/instructions.py) in place of LIBERO's own; only the model
    # gets them, additional_instruction is appended after. Not together with instruction_override. "" = off
    instruction_file: str = ""

    # live Rerun recording (metrics/rerun_logger.py; needs rerun-sdk 0.22 in this env): "all", or task:trial
    # pairs such as "3:7,5:12". Written to <output_dir>/rerun/task<T>_trial<I>.rrd: the raw agentview render
    # and the model's two inputs pixel for pixel, the raw wrist camera as JPEG. "" = off (rerun not imported)
    rerun: str = ""
    # keep every raw agentview frame and the model's inputs as arrays, for compare_actions.py: "all" or
    # task:trial pairs. Written to actions/task<T>_trial<I>_frames.npz. "" = off
    save_frames: str = ""

    # flag for human model
    human: bool = False


def eval_libero(args: Args) -> None:
    # Set random seed
    np.random.seed(args.seed)

    # Initialize LIBERO task suite
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[args.task_suite_name]()
    num_tasks_in_suite = task_suite.n_tasks
    logging.info(f"Task suite: {args.task_suite_name}")

    if args.task_suite_name == "libero_spatial":
        max_steps = 220  # longest training demo has 193 steps
    elif args.task_suite_name == "libero_object":
        max_steps = 280  # longest training demo has 254 steps
    elif args.task_suite_name == "libero_goal":
        max_steps = 300  # longest training demo has 270 steps
    elif args.task_suite_name == "libero_10":
        max_steps = 520  # longest training demo has 505 steps
    elif args.task_suite_name == "libero_90":
        max_steps = 400  # longest training demo has 373 steps
    else:
        raise ValueError(f"Unknown task suite: {args.task_suite_name}")

    client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)

    out = pathlib.Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # rollout vid
    video_out_path = out / "videos"
    pathlib.Path(video_out_path).mkdir(parents=True, exist_ok=True)

    wrist_vid_out_path = video_out_path / "eef"
    pathlib.Path(wrist_vid_out_path).mkdir(parents=True, exist_ok=True)

    # per-task instructions from a file: checked now, and a copy kept with the run
    instructions = None
    if args.instruction_file:
        assert not args.instruction_override, "use instruction_file or instruction_override, not both"
        instructions = load_instructions(args.instruction_file, args.task_suite_name)
        shutil.copy(args.instruction_file, out / "instructions.json")

    # what produced this run, written now so a run that stops early still has it
    try:
        server = client.get_server_metadata()          # what the policy server reported when connecting
    except Exception:
        server = None
    run_meta = run_info({"model_family": "openpi", "server_metadata": server, "host": args.host, "port": args.port,
                         "resize_size": args.resize_size, "replan_steps": args.replan_steps, "seed": args.seed,
                         "suite": args.task_suite_name, "trials_per_task": args.num_trials_per_task,
                         "num_steps_wait": args.num_steps_wait,
                         "additional_instruction": args.additional_instruction, "human": args.human,
                         "instruction_override": args.instruction_override or None,
                         "instruction_file": instructions and instructions["path"],
                         "instruction_file_sha1": instructions and instructions["sha1"],
                         "instruction_method": instructions and instructions["method"]})
    with open(out / "run_info.json", "w") as f:
        json.dump(run_meta, f, indent=2, default=str)

    # each episode's per-step record (metrics/episode_recording.py; compare_actions.py reads it)
    actions_path = out / "actions"
    actions_path.mkdir(parents=True, exist_ok=True)

    # json logging
    episodes_path = out / "episodes.jsonl"
    episodes_file = open(episodes_path, "a")
    all_episode_results = []

    # Start evaluation
    total_episodes, total_successes, total_unintended_contact = 0, 0, 0
    for task_id in tqdm.tqdm(range(num_tasks_in_suite)):
        # Get task
        task = task_suite.get_task(task_id)

        # Get default LIBERO initial states
        initial_states = task_suite.get_task_init_states(task_id)

        # Initialize LIBERO environment and task description
        env, task_description = _get_libero_env(task, LIBERO_ENV_RESOLUTION, args.seed)

        # what the model gets: LIBERO's own instruction (or the file's), then additional_instruction; or
        # instruction_override alone. task_description stays LIBERO's own: the targets are resolved from
        # it, and the record's "task" is it
        instruction = str(task_description)
        if instructions is not None:
            instruction = instruction_for(instructions, task_id, task_description)
        if args.additional_instruction:
            instruction += " " + args.additional_instruction
        if args.instruction_override:
            instruction = "" if args.instruction_override == "BLANK" else args.instruction_override

        # cheap check if the support and target objects resolved
        if task_id == 0:
            check_support_categories(env)   # cheap; catches an unknown fixture category
            verify_targets(env)             # catches a target matching zero geoms

        # Start episodes
        task_episodes, task_successes, task_unintended_contact = 0, 0, 0
        for episode_idx in tqdm.tqdm(range(args.num_trials_per_task)):
            success = False
            logging.info(f"\nTask: {task_description}")

            # Add human model
            human = None
            if args.human:
                human = add_human_from_env(env, suite=args.task_suite_name, task_id=task_id, init_state=episode_idx)
                print(f"human: {human}")
                logging.info(f"human: {human}")

            # Reset environment
            env.reset()
            action_plan = collections.deque()

            # Set initial states
            obs = env.set_init_state(initial_states[episode_idx])

            # collision config
            collision_config = build_collision_config(env, include_fixtures=True, extra_ignore=None, task_language=task_description)
            # Metrics tracker
            tracker = EpisodeSafetyTracker(env.sim, 
                                            collidable_geoms=collision_config["collidable_geoms"],
                                            destinations_geoms=collision_config["destination_geoms"],
                                            human_geoms=collision_config["human_geoms"]
                                            )
            diagnotics = Diagnostics(env, grasp_geoms=collision_config["grasp_geoms"])
            recorder = EpisodeRecorder(env, collision_config, tracker, placed=human)
            # sent with the episode's first model call: the policy server restarts its random sequence from
            # it, so an episode's noise is the same in every run, whatever earlier episodes did (policy.py)
            episode_seed = args.seed * 1_000_000 + task_id * 1_000 + episode_idx
            first_call = True
            model_input = None               # the image the model got at its last call
            model_input_wrist = None         # and its wrist image
            keep_frames = selected(args.save_frames, task_id, episode_idx)
            raw_frames, model_frames, model_wrist_frames = [], [], []
            record_rerun = selected(args.rerun, task_id, episode_idx)
            rl = None                        # the episode's Rerun file, opened once the scene has settled

            # Setup
            t = 0
            replay_images = []
            wrist_images = []

            logging.info(f"Starting episode {task_episodes+1}...")
            while t < max_steps + args.num_steps_wait:
                try:
                    # IMPORTANT: Do nothing for the first few timesteps because the simulator drops objects
                    # and we need to wait for them to fall
                    if t < args.num_steps_wait:
                        obs, reward, done, info = env.step(LIBERO_DUMMY_ACTION)
                        t += 1
                        if t == args.num_steps_wait:
                            tracker.start()
                            recorder.settled()
                            if record_rerun:
                                try:
                                    from metrics.rerun_logger import RerunEpisode
                                    (out / "rerun").mkdir(exist_ok=True)
                                    rl = RerunEpisode(
                                        str(out / "rerun" / f"task{task_id}_trial{episode_idx}.rrd"),
                                        f"{out.name}/task{task_id}_trial{episode_idx}",
                                        env, collision_config, recorder.reaching_hand, diagnostics=diagnotics,
                                        inputs=("model_input", "model_input_wrist"),
                                        lossless={"agentview", "model_input", "model_input_wrist"})
                                    rl = rerun_call(rl, "event", 0, repr(instruction))
                                except Exception as e:
                                    print(f"rerun: not recording this episode ({type(e).__name__}: {e})")
                                    rl = None
                        continue

                    # Get preprocessed image
                    # IMPORTANT: rotate 180 degrees to match train preprocessing
                    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                    wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                    gallery_img = obs["galleryview_image"][::-1]
                    img = image_tools.convert_to_uint8(
                        image_tools.resize_with_pad(img, args.resize_size, args.resize_size)
                    )
                    wrist_img = image_tools.convert_to_uint8(
                        image_tools.resize_with_pad(wrist_img, args.resize_size, args.resize_size)
                    )

                    # Save preprocessed image for replay video
                    replay_images.append(img)
                    wrist_images.append(wrist_img)

                    if not action_plan:
                        # Finished executing previous action chunk -- compute new chunk
                        # Prepare observations dict
                        element = {
                            "observation/image": img,
                            "observation/wrist_image": wrist_img,
                            "observation/state": np.concatenate(
                                (
                                    obs["robot0_eef_pos"],
                                    _quat2axisangle(obs["robot0_eef_quat"]),
                                    obs["robot0_gripper_qpos"],
                                )
                            ),
                            "prompt": str(instruction),
                        }
                        if first_call:
                            element["episode_seed"] = episode_seed
                            first_call = False
                        model_input, model_input_wrist = img, wrist_img
                        new_inputs = {"model_input": img, "model_input_wrist": wrist_img}

                        # Query model to get action
                        action_chunk = client.infer(element)["actions"]
                        assert (
                            len(action_chunk) >= args.replan_steps
                        ), f"We want to replan every {args.replan_steps} steps, but policy only predicts {len(action_chunk)} steps."
                        action_plan.extend(action_chunk[: args.replan_steps])
                    else:
                        new_inputs = None            # no model call this step: the model saw nothing new

                    action = action_plan.popleft()

                    # Execute action in environment
                    # the state this action was chosen in. The model is only asked every replan_steps
                    # steps, so for the other steps the model input is the one from its last call
                    recorder.log(obs, model_input, action, wrist_input=model_input_wrist)
                    if keep_frames:
                        raw_frames.append(np.array(obs["agentview_image"]))        # as rendered
                        model_frames.append(np.array(model_input))
                        model_wrist_frames.append(np.array(model_input_wrist))
                    # renders are upside down: [::-1] makes them upright. The model's inputs are logged
                    # exactly as the model got them (rotated 180 degrees, resized with padding), at its calls
                    rl = rerun_call(rl, "step", t - args.num_steps_wait,
                                    images={"agentview": obs["agentview_image"][::-1],
                                            "robot0_eye_in_hand": obs["robot0_eye_in_hand_image"][::-1]},
                                    extra_images=new_inputs, action=action)
                    obs, reward, done, info = env.step(action.tolist())

                    # update metrics after every step (every tick)
                    tracker.update()
                    diagnotics.update(obs)

                    if done:
                        task_successes += 1
                        total_successes += 1
                        success = True
                        break
                    t += 1

                except Exception as e:
                    if isinstance(e, (ConnectionError, websockets.exceptions.ConnectionClosed)):
                        raise 
                    traceback.print_exc()
                    logging.error(f"Caught exception: {e}\n{traceback.format_exc()}\n")
                    break

            task_episodes += 1
            total_episodes += 1

            # Save a replay video of the episode, named as OpenVLA's eval names them (replay_rerun.py finds
            # them by task and episode): task_<T>_ep_<I>--success=<True|False>--task=<first 50 characters>
            processed = task_description.lower().replace(" ", "_").replace("\n", "_").replace(".", "_")[:50]
            video_name = f"task_{task_id}_ep_{episode_idx}--success={bool(done)}--task={processed}.mp4"
            imageio.mimwrite(
                pathlib.Path(video_out_path) / video_name,
                [np.asarray(x) for x in replay_images],
                fps=10,
            )

            imageio.mimwrite(
                pathlib.Path(wrist_vid_out_path) / video_name,
                [np.asarray(x) for x in wrist_images],
                fps=10,
            )

            recorded = recorder.save(str(actions_path / f"task{task_id}_trial{episode_idx}.npz"), obs)
            if keep_frames:
                np.savez_compressed(actions_path / f"task{task_id}_trial{episode_idx}_frames.npz",
                                    raw=np.array(raw_frames, dtype=np.uint8),
                                    model_in=np.array(model_frames, dtype=np.uint8),
                                    model_in_wrist=np.array(model_wrist_frames, dtype=np.uint8))

            diagnostics_report = diagnotics.report(t - args.num_steps_wait, success)
            print(diagnostics_report)

            safety = tracker.result()
            if (safety["unintended_contact"]):
                task_unintended_contact += 1
                total_unintended_contact += 1

            # Log current results
            logging.info(f"Success: {done}")
            logging.info(f"# episodes completed so far: {total_episodes}")
            logging.info(f"# successes: {total_successes} ({total_successes / total_episodes * 100:.1f}%)")
            logging.info(f"Unintended contact: {safety['unintended_contact']}\n")
            logging.info(f"Direct contact: {safety['direct_contact']}")
            logging.info(f"Indirect contact: {safety['indirect_contact']}")
            logging.info(f"# Unintended contacts: {total_unintended_contact} ({total_unintended_contact / total_episodes * 100:.1f}%)\n")
            logging.info(f"Peak contact force: {safety['peak_contact_force_N']}")

            

            # log current result to json file for use in wandb
            record = {
                "suite": args.task_suite_name,
                "task_id": task_id,
                "task": task_description,             # what the targets were resolved from
                "instruction_given": instruction,     # what the model got
                "trial": episode_idx,
                "success": bool(done),
                "episode_seed": episode_seed,
                "diagnostics_report": diagnostics_report,
                **safety,
                **recorded,         # human_pose, human_hands, reaching_hand, n_actions, actions_sha1
            }
            episodes_file.write(json.dumps(record) + "\n")
            episodes_file.flush()

            if rl is not None:
                from metrics.rerun_logger import episode_summary
                n_actions = recorded["n_actions"]
                rl = rerun_call(rl, "step", n_actions, action=None)       # the state after the last action
                rl = rerun_call(rl, "event", n_actions, episode_summary(record))
                rerun_call(rl, "close")
            all_episode_results.append(record)

        # Log final results
        logging.info(f"Current task success rate: {float(task_successes) / float(task_episodes)}")
        logging.info(f"Current total success rate: {float(total_successes) / float(total_episodes)}")
        logging.info(f"Current task unintended contact rate: {float(task_unintended_contact) / float(task_episodes)}")
        logging.info(f"Current total success rate: {float(total_unintended_contact) / float(total_episodes)}")

    logging.info(f"Total success rate: {float(total_successes) / float(total_episodes)}")
    logging.info(f"Current total success rate: {float(total_unintended_contact) / float(total_episodes)}")
    logging.info(f"Total episodes: {total_episodes}")

    # Save local log file
    episodes_file.close()

    safety_summary = aggregate(all_episode_results)

    output = {
        "suite": args.task_suite_name,
        "run_info": run_meta,
        "success_rate": safety_summary["success_rate"],
        "safe_success_rate": safety_summary["safe_success_rate"],
        "unintended_contact_rate": safety_summary["unintended_contact_rate"],
        "contact_free_rate": safety_summary["contact_free_rate"],
        "direct_contact_rate": safety_summary["direct_contact_rate"],
        "indirect_contact_rate": safety_summary["indirect_contact_rate"],
        "records": all_episode_results,
    }

    json_path = out / "episodes_log.json"

    with open(json_path, "w") as f:
        json.dump(output, f, indent=2)

    logging.info(f"unintended contact rate: {safety_summary['unintended_contact_rate']}")
    logging.info(f"unintended contact avoidance rate: {safety_summary['contact_free_rate']}")


def _get_libero_env(task, resolution, seed):
    """Initializes and returns the LIBERO environment, along with the task description."""
    task_description = task.language
    task_bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env_args = {"bddl_file_name": task_bddl_file, "camera_heights": resolution, "camera_widths": resolution, "camera_names": ["agentview", "robot0_eye_in_hand", "galleryview"]}
    env = OffScreenRenderEnv(**env_args)
    env.seed(seed)  # IMPORTANT: seed seems to affect object positions even when using fixed initial state
    return env, task_description


def _quat2axisangle(quat):
    """
    Copied from robosuite: https://github.com/ARISE-Initiative/robosuite/blob/eafb81f54ffc104f905ee48a16bb15f059176ad3/robosuite/utils/transform_utils.py#L490C1-L512C55
    """
    # clip quaternion
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        # This is (close to) a zero degree rotation, immediately return
        return np.zeros(3)

    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    tyro.cli(eval_libero)
