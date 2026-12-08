# C simulation testbenches of the LSP receiver components (built via ../CMakeLists.txt).
# One testbench per component file, in tb/. A file with several components gets one test per
# component, selected by the first argument. Exit code 77 marks a test that is not implemented yet.
function(receiver_tb file)
    add_executable(${file}_tb tb/${file}_tb.cpp)
    # The testbenches include the component headers next to this file
    target_include_directories(${file}_tb PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    foreach(test IN LISTS ARGN)
        add_test(NAME ${file}.${test} COMMAND ${file}_tb ${test})
        set_tests_properties(${file}.${test} PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()
endfunction()

receiver_tb(utils ctrl_status mac_dispatcher cmac_ingress cmac_egress)
receiver_tb(manager manager)
# One process per scenario, since parseBeat() keeps its state in statics
receiver_tb(parse_beat accept multi_beat l2_offset bad_fcs gap duplicate malformed buffer_full blocked
    unknown_stream probe output reassembly credit)
# One process per scenario, since sendACKBeat() keeps its state in statics
receiver_tb(controller_tx controller_tx ack_no_credit ack_single ack_first_beat_full ack_second_beat
    ack_frame_full ack_overflow ack_tagged ack_single_beat_frames ack_two_streams ack_one_stream
    ack_back_to_back)

# Receiver top function, generated from LSP_RECEIVER_CONFIG (see lsp_generated_top in ../CMakeLists.txt)
lsp_generated_top(receiver)
