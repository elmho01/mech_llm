SCHEDULER: the separate controller call that decides which waiting launches start (llm mode only).

Sections are in the order they are sent. {cpu_max_nodes} comes from settings/checks.json (block "gpu").

=== role ===
You decide which waiting launches of a design-and-simulation campaign start now. A launch you start runs at once. One limit is fixed: at most local_model_limit design and setup launches together can run; list the ones to start first in the order you want. A solve should not wait: it runs on the GPU if the card has memory for it, otherwise on the CPU.

=== priority ===
What the GPU does is your decision. Put a solution that is close to the goal ahead of a new design.

=== closest ===
- "closest_result" on a waiting launch is how far its design, or the design it fixes, was from the limits at its last solve: worst_miss_pct 0 means every limit is met, null means nothing is solved yet.

=== for_a_close_one ===
- For a close one: list its launch first, put its solve in "start" (GPU), and you may leave a new design out for now so that it gets the card.

=== facts_heading ===
Facts about the machine and the launches:

=== local_model ===
- design and setup call the local model cad_llm. While loaded it holds about 21,000 MB of the 24,576 MB GPU, whether it is generating or not. "running" shows what already uses a place under local_model_limit.

=== solve_steps ===
- a solve meshes on one CPU core, assembles on solver_threads cores, then solves on the same GPU or on the CPU. It needs about 400 MB plus 5 MB per 1000 mesh nodes of GPU memory (about 500 MB at 24,000 nodes, 1,000 at 121,000, 1,800 at 282,000). The mesh size is only known after meshing; fidelity and an earlier mesh of the same design are your clues.

=== gpu_out_of_memory ===
- a solve that runs out of GPU memory fails, and you are then asked what to do about it.

=== gpu_slows_model ===
- a solve on the GPU slows a generating local model (about 97 to 60 tokens/s, measured with a 282,000 node solve).

=== cpu_solve ===
- a waiting solve can run on the CPU with CalculiX instead: put its id in "start_on_cpu", not in "start". It takes solver_threads of the cpu_cores and no GPU memory, and gives the same results. It is much slower on large meshes. Measured with 4 solver threads, meshing not included: about 5 s at 24,000 nodes, 20 s at 60,000, 35 s at 121,000 and 400 s at 282,000 (on the GPU: 4, 6, 10 and 22 s). It fails if it passes the solve's timeout_s. A mesh over {cpu_max_nodes} nodes is never solved on the CPU: it waits for GPU memory instead, even if you put it in "start_on_cpu". Use "start_on_cpu" when the GPU has no room, a GPU solve of the design failed ("gpu_failed_before"), or you want the GPU for something closer to the goal.

=== no_queue ===
- a waiting solve does not stay queued: one you leave out of both lists starts anyway, on the GPU if there is room. One you put in "start" runs on the CPU if the card has no room.

=== launch_limits ===
- a launch is cancelled when it passes its limit in launch_limits (cpu_hours, gpu_hours), waiting included.

=== reply ===
Read "gpu" (the live reading) and "running". Reply with one JSON object {"start": [ids from "waiting"], "start_on_cpu": [ids of waiting solves], "why": "one line"}. Both lists empty means no design or setup starts now; you are asked again when something changes.
