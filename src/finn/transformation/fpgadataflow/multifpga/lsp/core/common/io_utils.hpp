// IO of a node at the CMAC, shared by sender and receiver: dispatches each frame from the CMAC by its
// source MAC address to the streams of that peer, and forwards whole frames round robin to the CMAC.
#ifndef LSP_COMMON_IO_UTILS_HPP
#define LSP_COMMON_IO_UTILS_HPP

#include <hls_stream.h>
#include <hls_task.h>
#include "common.hpp"
#include "helpers.hpp"

namespace lsp {
    namespace utils {
        // Effectively a dict that maps the MAC addresses of the peers (Peers, an mac_index_lookup_t) to AXI
        // Streams. These streams are connected to the connecting kernels which read the beats.
        // Frames are forwarded unchanged; the connection parses the L2 header itself.
        template<typename Peers>
        struct mac_dispatcher {
            // Stream array used to forward data, indexed by connection index
            hls::stream<beat_t> (&streams)[Peers::N];

            // Construct with the given array
            explicit mac_dispatcher(hls::stream<beat_t> (&s)[Peers::N]) : streams(s) {}

            /** Forward the given data to the stream of the peer with the given MAC address. If the
            address is unknown, nothing is done. */
            void forwardData(const MAC& sourceMAC, const beat_t& data) {
                // An unknown MAC yields Peers::INVALID_INDEX, which matches no stream
                const typename Peers::index_t idx = Peers::getIndexFromMAC(sourceMAC);
                for (size_t i = 0; i < Peers::N; ++i) {
                    #pragma HLS unroll
                    if (i == idx) {
                        streams[i].write(data);
                    }
                }
            }
        };

        enum class manager_rx_state : unsigned char {
            EXPECT_FRAME_START,
            EXPECT_BEAT
        };

        /** Forward one beat from ingress to the stream of the peer that sent its frame. The peer is
        taken from the source MAC address in beat 0 and kept until the frame's last beat. */
        template<typename Peers>
        void dispatchByMAC(
            hls::stream<beat_t>& ingress,
            hls::stream<beat_t> (&peerStreams)[Peers::N]
        ) {
            // State kept across iterations
            static manager_rx_state state = manager_rx_state::EXPECT_FRAME_START;
            static MAC sourceMAC;

            // Create the dispatcher
            mac_dispatcher<Peers> dispatcher(peerStreams);

            // Get the MAC and dispatch until a new frame arrives
            beat_t data = ingress.read();
            if (state == manager_rx_state::EXPECT_FRAME_START) {
                // Read the source MAC so that we can dispatch to the correct kernel (bytes 6-11)
                sourceMAC = helpers::swapBytes<48>(data.data, 95, 48);
            }
            dispatcher.forwardData(sourceMAC, data);
            if (data.last) {
                state = manager_rx_state::EXPECT_FRAME_START;
            } else {
                state = manager_rx_state::EXPECT_BEAT;
            }
        }


        /** Forward from the source stream to the egress until tlast==1 was seen.  */
        inline void forwardUntilLastBeat(hls::stream<beat_t>& target, hls::stream<beat_t>& source) {
            beat_t beat;
            do {
                beat = source.read();
                target.write(beat);
            } while (!beat.last);
        }

        /** In round-robin fashion select a stream, read beats from it until tlast was seen. Only forwards
        whole frames. If no stream has data, this does nothing. */
        template<size_t N>
        void rotatingFrameForwarder(
            hls::stream<beat_t>& out,
            hls::stream<bool, CMAC_BEAT_BUFFER>& frameComplete,
            hls::stream<beat_t> (&sourceStreams)[N]
        ) {
            // Selector to decide which control stream may write
            static helpers::round_robin_selector_t<N> selector;

            // Write into egress. select() returns N if no stream holds a frame
            auto selectedStream = selector.select(sourceStreams);
            if (selectedStream == N) {
                return;
            }
            forwardUntilLastBeat(out, sourceStreams[selectedStream]);
            frameComplete.write(true);
            selector.advancePast(selectedStream);
        }

        /* IO handling at the CMAC, one per node:
        - Buffers an entire frame from CMAC
        - Sends data out to CMAC, once a whole frame is complete to not leave gaps
        - INCOMING frames are dispatched to streams by their MAC address
        - OUTGOING frames are selected rotating/round-robin-wise. Only sends full frames.
        Peers (a mac_index_lookup_t) gives the dispatched stream of each peer address, and Sources the
        number of streams whose frames go to the CMAC. */
        template<typename Peers, size_t Sources>
        void cmacIOManager(
            hls::stream<axis_beat_t> &fromCMAC,
            hls::stream<axis_beat_t> &toCMAC,
            hls::stream<beat_t> (&dispatchedStreams)[Peers::N],
            hls::stream<beat_t> (&sourceStreams)[Sources]
        ) {
            #pragma HLS dataflow
            hls_thread_local hls::stream<beat_t, CMAC_BEAT_BUFFER> ingress("ingress");
            hls_thread_local hls::stream<beat_t, CMAC_BEAT_BUFFER> egress("egress");
            hls_thread_local hls::stream<bool, CMAC_BEAT_BUFFER> egressFrames("egressFrames");

            // fromCMAC -> cmacIngress -> ingress, and egress -> cmacEgress -> toCMAC
            hls_thread_local hls::task ingressTask(cmacIngress, fromCMAC, ingress);
            hls_thread_local hls::task egressTask(cmacEgress, egress, egressFrames, toCMAC);

            // The C simulation model of hls::task passes a stream array as a pointer, which does not
            // convert back to the array reference of dispatchByMAC and rotatingFrameForwarder, so in C
            // simulation these tasks get a lambda instead.
#ifdef __SYNTHESIS__
            // ingress -> dispatchByMAC -> dispatchedStreams
            hls_thread_local hls::task dispatchTask(dispatchByMAC<Peers>, ingress, dispatchedStreams);
            // sourceStreams -> rotatingFrameForwarder -> egress, egressFrames
            hls_thread_local hls::task forwardTask(
                rotatingFrameForwarder<Sources>, egress, egressFrames, sourceStreams
            );
#else
            hls_thread_local hls::task dispatchTask(
                [&in = ingress, &out = dispatchedStreams]() { dispatchByMAC<Peers>(in, out); }
            );
            hls_thread_local hls::task forwardTask(
                [&out = egress, &frames = egressFrames, &in = sourceStreams]() {
                    rotatingFrameForwarder<Sources>(out, frames, in);
                }
            );
#endif
        }
    }
}
#endif  // LSP_COMMON_IO_UTILS_HPP
