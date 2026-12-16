# LSP sender components (built via ../CMakeLists.txt).

# C simulation testbenches, one per component file in tb/ (see lsp_tb in ../CMakeLists.txt).
# Each scenario runs in its own process.
lsp_tb(stream_gate split narrow partial throughput credit credit_wrap blocked no_data_no_blocked)
lsp_tb(frame_buffer pass_through open_frame keep ack nack_replay nack_mid_frame nack_nothing space wrap)
lsp_tb(planner first_beat split partial round_robin blocked no_data)
lsp_tb(frame_closer multi_beat single_beat close_only back_to_back frame_sequence no_input)
