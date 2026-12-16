# C simulation testbenches of the LSP receiver components (built via ../CMakeLists.txt).
# One testbench per component file, in tb/ (see lsp_tb in ../CMakeLists.txt). A file with several
# components gets one test per component, selected by the first argument.
lsp_tb(utils ctrl_status cmac_ingress cmac_egress)
# One process per scenario, since parseBeat() keeps its state in statics
lsp_tb(parse_beat accept multi_beat l2_offset bad_fcs gap duplicate malformed buffer_full blocked
    unknown_stream probe output reassembly credit)
# One process per scenario, since sendACKBeat() keeps its state in statics
lsp_tb(controller_tx controller_tx ack_no_credit ack_single ack_first_beat_full ack_second_beat
    ack_frame_full ack_overflow ack_tagged ack_single_beat_frames ack_two_streams ack_one_stream
    ack_back_to_back)
