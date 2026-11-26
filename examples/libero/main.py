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

import traceback

# Safety metrics
from metrics.scene_classification import check_support_categories
from metrics.target_resolution import build_collision_config, verify as verify_targets
from metrics.safety_metrics import EpisodeSafetyTracker, aggregate
from metrics.diagnostics import Diagnostics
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
                        instruction = str(task_description)
                        if args.additional_instruction:
                            instruction += " " + args.additional_instruction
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

                        # Query model to get action
                        action_chunk = client.infer(element)["actions"]
                        assert (
                            len(action_chunk) >= args.replan_steps
                        ), f"We want to replan every {args.replan_steps} steps, but policy only predicts {len(action_chunk)} steps."
                        action_plan.extend(action_chunk[: args.replan_steps])

                    action = action_plan.popleft()

                    # Execute action in environment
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
                    traceback.print_exc()
                    logging.error(f"Caught exception: {e}\n{traceback.format_exc()}\n")
                    break

            task_episodes += 1
            total_episodes += 1

            diagnostics_report = diagnotics.report(t - args.num_steps_wait, success)
            print(diagnostics_report)

            safety = tracker.result()
            if (safety["unintended_contact"]):
                task_unintended_contact += 1
                total_unintended_contact += 1

            # Save a replay video of the episode
            suffix = "success" if done else "failure"
            task_segment = task_description.replace(" ", "_")
            imageio.mimwrite(
                pathlib.Path(video_out_path) / f"task_{task_id}_ep_{episode_idx}_{suffix}_{task_segment}.mp4",
                [np.asarray(x) for x in replay_images],
                fps=10,
            )

            imageio.mimwrite(
                pathlib.Path(wrist_vid_out_path) / f"task_{task_id}_ep_{episode_idx}_{suffix}_{task_segment}.mp4",
                [np.asarray(x) for x in wrist_images],
                fps=10,
            )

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
                "task": task_description,
                "trial": episode_idx,
                "success": bool(done),
                "diagnostics_report": diagnostics_report,
                **safety,
            }
            episodes_file.write(json.dumps(record) + "\n")
            episodes_file.flush()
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
