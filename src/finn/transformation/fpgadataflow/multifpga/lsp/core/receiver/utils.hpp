#ifndef LSP_RECEIVER_UTILS_HPP
#define LSP_RECEIVER_UTILS_HPP

#include "common.hpp"
#include "constants.hpp"
#include "helpers.hpp"
#include <ap_axi_sdata.h>

namespace lsp {
    namespace receiver {
        using namespace utils;


        /** Reads an incoming frame until the frame is complete. Sets the beat.user value to the value
        of the last one of the incoming frame (effectively moving the frame-is-malformed message to the
        beginning of the frame instead of to the end). */
        template <size_t ConnId>
        void frameGate(hls::stream<beat_t>& incoming, hls::stream<beat_t>& outgoing) {
        #pragma HLS pipeline II=1
            // +2: a read and a write in the same call must never make the write block
            static hls::stream<beat_t, constants::MAX_BEATS_PER_FRAME + 2> beats;
            // One verdict per buffered frame; at most one frame per beat
            static hls::stream<ap_uint<1>, constants::MAX_BEATS_PER_FRAME + 2> verdicts;
            static bool draining = false;
            static ap_uint<1> badFCS = 0;

            // Start sending a frame once its verdict is known; all its beats are buffered by then
            if (!draining) {
                draining = verdicts.read_nb(badFCS);
            }
            if (draining) {
                beat_t out = beats.read();
                out.user = badFCS;
                outgoing.write(out);
                draining = !out.last;
            }

            beat_t in;
            if (incoming.read_nb(in)) {
                beats.write(in);
                if (in.last) {
                    verdicts.write(in.user);
                }
            }
        }



        /** CTRL status of one connection with Streams streams, sent by its parseBeat to the
        controller_tx whenever a CTRL frame becomes due. The controller_tx reads it non-blocking and
        merges every status into the one it holds per connection (see takeNewer), so parseBeat never
        has to wait for the controller_tx.

        There are four cases:
        - NACK immediately (nackImmediately, makeNACKImmediately): a NACK for expectedFSN, at once.
        - ACK immediately (ackImmediately, makeACKImmediately or makeACK<true>): a CREDIT_ACK at
          once, with the limits of the changed streams.
        - ACK when ready (neither flag, changed != 0, makeACK<false>): a CREDIT_ACK with the limits
          of the changed streams, once the controller_tx has time.
        - FSN update (neither flag, changed == 0, makeFSNUpdate): no frame. An accepted frame is not
          ACKed on its own; its ACK rides on the next CREDIT_ACK. The update keeps the
          controller_tx's expectedFSN current, which closes an open gap.
        Both flags can be pending at once, e.g. after a malformed frame with a BLOCKED report: a NACK
        carries no credit records, so the controller_tx then sends both frames.
        */
        template<int Streams>
        struct ctrl_status_t {
            static constexpr int STREAMS = Streams;
            static_assert(Streams >= 1, "A connection has at least one stream");
            static_assert(
                Streams <= constants::MAX_STREAMS_PER_CONNECTION,
                "Too many streams: the stream IDs must leave FILLER_STREAM_ID free"
            );

            // Next expected FSN: the cumulative ACK, and the FSN a NACK replays from. A state, so
            // every status carries the current value
            ap_uint<constants::FSN_WIDTH> expectedFSN = 0;
            // Send a NACK for expectedFSN at once: a gap, or a lost, corrupt or malformed frame at
            // expectedFSN
            bool nackImmediately = false;
            // Send a CREDIT_ACK at once instead of when the controller_tx has time: a BLOCKED
            // report, a PROBE without a gap, or a duplicate frame
            bool ackImmediately = false;
            // Absolute credit limit per stream, consumed + ring capacity mod 2^32.
            // Absolute, not the free space: the sender cannot tell which of its in-flight words a
            // free count already covers, and a lost absolute limit is repaired by the next one
            ap_uint<constants::CREDIT_LIMIT_WIDTH> limit[Streams] = {};
            // Streams whose limit is due in a credit record, e.g. after half a ring was freed or for
            // a BLOCKED stream. Only these limits are sent, so the others may be stale
            ap_uint<Streams> changed = 0;

            /** Merge a newer status into this one. expectedFSN is a state, so the newer value replaces
            the held one; a limit is replaced only if the newer status marks its stream as changed, since
            the other limits of a status are not set. nackImmediately, ackImmediately and changed are
            events, so pending ones stay set until the controller_tx has sent the frame and cleared
            them. A pending NACK only stays while expectedFSN is unchanged: once it advanced, the
            NACKed frame has arrived. */
            void takeNewer(const ctrl_status_t& newer) {
                #pragma HLS inline
                nackImmediately =
                    (nackImmediately && newer.expectedFSN == expectedFSN) || newer.nackImmediately;
                expectedFSN = newer.expectedFSN;
                ackImmediately = ackImmediately || newer.ackImmediately;
                for (int s = 0; s < Streams; ++s) {
                    #pragma HLS unroll
                    if (newer.changed.bit(s) == 1) {
                        limit[s] = newer.limit[s];
                    }
                }
                changed |= newer.changed;
            }

            /** NACK immediately: a gap, or a lost, corrupt or malformed frame at expectedFSN. */
            static ctrl_status_t makeNACKImmediately(ap_uint<constants::FSN_WIDTH> expectedFSN) {
                ctrl_status_t ctrl;
                ctrl.expectedFSN = expectedFSN;
                ctrl.nackImmediately = true;
                return ctrl;
            }

            /** ACK immediately without credit: a PROBE without a gap, or a duplicate frame. */
            static ctrl_status_t makeACKImmediately(ap_uint<constants::FSN_WIDTH> expectedFSN) {
                ctrl_status_t ctrl;
                ctrl.expectedFSN = expectedFSN;
                ctrl.ackImmediately = true;
                return ctrl;
            }

            /** ACK with the current limit of one stream, e.g. a BLOCKED stream. With Immediately the
            CREDIT_ACK goes out at once, otherwise when the controller_tx has time. A stream ID the
            connection does not have adds no credit record; the status is then an ACK immediately
            without credit, or an FSN update. */
            template<bool Immediately, typename Buffers>
            static ctrl_status_t makeACK(
                ap_uint<constants::FSN_WIDTH> expectedFSN,
                ap_uint<constants::STREAM_ID_WIDTH> stream,
                Buffers& buffers
            ) {
                ctrl_status_t ctrl = makeFSNUpdate(expectedFSN);
                // Bounds check, so that no limit is written outside of the array
                if (stream < Streams) {
                    ctrl.changed[stream] = 1;
                    ctrl.limit[stream] = buffers.creditUpdate(stream);
                }
                if (Immediately) {
                    ctrl.ackImmediately = true;
                }
                return ctrl;
            }

            template<bool Immediately, typename Buffers>
            static ctrl_status_t makeACK(
                ap_uint<constants::FSN_WIDTH> expectedFSN,
                const bool updateStream[Streams],
                Buffers& buffers
            ) {
                ctrl_status_t ctrl = makeFSNUpdate(expectedFSN);
                for (int s = 0; s < Streams; s++) {
                    #pragma HLS unroll
                    if (updateStream[s]) {
                        ctrl.changed[s] = 1;
                        ctrl.limit[s] = buffers.creditUpdate(s);
                    }
                }
                if (Immediately) {
                    ctrl.ackImmediately = true;
                }
                return ctrl;
            }

            /** FSN update: an accepted frame. Sends no frame, but keeps the controller_tx's
            expectedFSN current, so an open gap closes. */
            static ctrl_status_t makeFSNUpdate(ap_uint<constants::FSN_WIDTH> expectedFSN) {
                ctrl_status_t ctrl;
                ctrl.expectedFSN = expectedFSN;
                return ctrl;
            }

            /** ACK with the limits of every stream whose credit update is due, after its consumer
            freed enough space. With Immediately the CREDIT_ACK goes out at once, otherwise when the
            controller_tx has time. changed stays 0 if no update is due; without Immediately the
            status is then an FSN update and need not be sent. */
            template<bool Immediately, typename Buffers>
            static ctrl_status_t makeACK(
                ap_uint<constants::FSN_WIDTH> expectedFSN,
                Buffers& buffers
            ) {
                ctrl_status_t ctrl = makeFSNUpdate(expectedFSN);
                for (int s = 0; s < Streams; ++s) {
                    #pragma HLS unroll
                    if (buffers.creditUpdateDue(s)) {
                        ctrl.changed[s] = 1;
                        ctrl.limit[s] = buffers.creditUpdate(s);
                    }
                }
                if (Immediately) {
                    ctrl.ackImmediately = true;
                }
                return ctrl;
            }
        };

        /** CTRL status collected by parseBeat and sent to the controller_tx as one status. A call of
        parseBeat can produce several statuses, but its CTRL status stream takes only one write per
        cycle, so the statuses are merged here (see takeNewer) and sent together. */
        template<int Streams>
        struct pending_ctrl_status_t {
            ctrl_status_t<Streams> status;
            bool pending = false;

            /** Merge a status into the collected one. */
            void add(const ctrl_status_t<Streams>& newer) {
                #pragma HLS inline
                status.takeNewer(newer);
                pending = true;
            }

            /** Send the collected status, if any. If the stream is full, it stays for the next try. */
            void trySend(hls::stream<ctrl_status_t<Streams>>& stream) {
                #pragma HLS inline
                if (pending && stream.write_nb(status)) {
                    // The events are sent; expectedFSN and the limits are states and stay
                    status.nackImmediately = false;
                    status.ackImmediately = false;
                    status.changed = 0;
                    pending = false;
                }
            }
        };
    }
}
#endif  // LSP_RECEIVER_UTILS_HPP
