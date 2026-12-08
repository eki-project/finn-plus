#ifndef LSP_SENDER_FRAME_BUFFER_HPP
#define LSP_SENDER_FRAME_BUFFER_HPP

#include <ap_int.h>
#include <hls_stream.h>

#include "comptime.hpp"
#include "constants.hpp"
#include "common.hpp"
#include "frame_lookup_table.hpp"
#include "helpers.hpp"
#include "utils.hpp"


namespace lsp {
    namespace sender {
        using namespace utils;

        /* Store frames beat-wise. Earlier beats within a frame are further back. */
        template<int Depth>
        struct frame_buffer_t {
            static constexpr int PosWidth = clog2(Depth);
            using position_t = ap_uint<PosWidth>;
            // The buffer cannot store anything if not even one frame has space
            static_assert(Depth > constants::MAX_BEATS_PER_FRAME,
                "Depth must be larger than MAX_BEATS_PER_FRAME, or the ring never has space for a frame.");

            // Points to newest beat
            position_t front = 0;
            fsn_t frontFSN = 0;

            // Points to current read position (equal to or behind front)
            position_t head = 0;

            // Points to the last valid beat
            position_t tail = 0;

            beat_t entries[Depth];
            frame_lookup_table<Depth> fsnTable;

            position_t beatsThisFrame = 0;

            // Lookup result of a NACK, applied in the next call
            frame_entry_t<PosWidth> nackEntry;
            bool nackPending = false;

            /* Return whether the ring buffer has enough space for an entire max size frame. Keeps at least one
            beat free, so that front == tail always means empty and never full. */
            bool hasSpaceForFrame() {
                #pragma HLS inline
                // The difference of two ap_uint is a wider signed value; truncating it to position_t
                // makes it wrap around the ring
                position_t used = front - tail;
                return Depth - used > constants::MAX_BEATS_PER_FRAME;
            }

            /* Insert a beat. On last beat make an entry into frame lookup table and increment internal FSN counter.
            Does _NOT_ check for space. The caller needs to check using hasSpaceForFrame. This can be checked in an earlier cycle,
            and will still be valid next cycle. */
            void insert(beat_t &beat) {
                #pragma HLS inline
                entries[front] = beat;
                front++;
                if (beat.last) {
                    fsnTable.insert(frontFSN, frame_entry_t<PosWidth>{front - (beatsThisFrame + 1), beatsThisFrame + 1});
                    beatsThisFrame = 0;
                    frontFSN++;
                } else {
                    beatsThisFrame++;
                }
            }

            void run(hls::stream<beat_t> &fromAssembly, hls::stream<ctrl_message_t> &fromCtrl, hls::stream<beat_t> &toSend) {
                #pragma HLS inline
                #pragma HLS bind_storage variable=entries type=ram_s2p impl=bram
                #pragma HLS dependence variable=fsnTable.entries inter false
                beat_t currentBeat;
                ctrl_message_t currentCtrl;

                // Apply the NACK looked up in the previous call, so that the address of entries[head]
                // comes from a register and not from the lookup table read
                if (nackPending) {
                    head = nackEntry.pos;
                    nackPending = false;
                }

                // Handle control streams
                if (fromCtrl.read_nb(currentCtrl)) {
                    if (currentCtrl.type == message_type::ACK) {
                        processACK(currentCtrl.fsn);
                    } else if (currentCtrl.type == message_type::NACK) {
                        processNACK(currentCtrl.fsn);
                    }
                }

                // Read if available
                tryReadInto(toSend);

                // Handle insertion
                if (fromAssembly.read_nb(currentBeat)) {
                    insert(currentBeat);
                }
            }

            /* Try to read a beat from the head pointer, advancing it. If the head is already
            at the front, this does nothing. */
            void tryReadInto(hls::stream<beat_t> &out) {
                if (head != front) {
                    if(out.write_nb(entries[head])) {
                        head++;
                    }
                }
            }

            /* Process a NACK with the supplied FSN. Look up the position of the frame in the ring buffer;
            the next call moves the head pointer back to it. */
            void processNACK(const fsn_t &expectedFSN) {
                #pragma HLS inline
                // Every frame is acked, so there is nothing to replay. The lookup table has no entry for
                // frontFSN yet and would return the one of frontFSN - Depth.
                if (expectedFSN != frontFSN) {
                    nackEntry = fsnTable.getEntry(expectedFSN);
                    nackPending = true;
                }
            }

            /* Process an ACK with the supplied FSN. Moves forward the tail pointer and drops the entries
            up until the supplied FSN from the frame lookup table. */
            void processACK(const fsn_t &expectedFSN) {
                #pragma HLS inline
                fsnTable.dropUntil(expectedFSN);
                if (expectedFSN == frontFSN) {
                    // Every frame is acked and the lookup table has no entry for frontFSN yet: the ring is
                    // empty up to the start of the frame currently being inserted
                    tail = front - beatsThisFrame;
                } else {
                    tail = fsnTable.getEntry(expectedFSN).pos;
                }
            }

        };

        /* hls::task needs a free function. Every connection gets its own instantiation through Conn,
        and with it its own buffer. */
        template<int Conn, int Depth>
        void frameBuffer(
            hls::stream<beat_t> &fromAssembly,
            hls::stream<ctrl_message_t> &fromCtrl,
            hls::stream<beat_t> &toSend
        ) {
            #pragma HLS pipeline II=1
            static frame_buffer_t<Depth> buffer;
            buffer.run(fromAssembly, fromCtrl, toSend);
        }
    }
}


#endif
