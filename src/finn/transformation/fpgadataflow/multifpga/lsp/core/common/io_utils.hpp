#ifndef LSP_COMMON_IO_UTILS_HPP
#define LSP_COMMON_IO_UTILS_HPP

#include <hls_stream.h>
#include "common.hpp"
#include "helpers.hpp"

namespace lsp {
    namespace utils {
        /** Pass on each frame from the CMAC only once it is complete, with its FCS verdict in `user` on
        every beat. The CMAC sets `user` only on the last beat of a frame with a bad FCS, so a parser
        that sees the frame without the gate learns about a bad frame too late. */
        inline void fcsGate(hls::stream<beat_t>& incoming, hls::stream<beat_t>& outgoing) {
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

        /** Decides for each incoming frame from the fcsGate which connection receives it: first the
        role by frameType, then the connection of that role by source MAC address.
        - A receiver connection accepts DATA and PROBE frames (ReceiverPeers).
        - A sender connection accepts CREDIT_ACK and NACK frames (SenderPeers).
        - Any other frame, or a frame from an unknown MAC, goes to no connection.
        CMAC -> peer_dispatcher_t -> Receiver/Sender (indexed by MAC)
        route() only decides: it sets `receiver` and `sender`, and the caller writes the
        beat to the stream with that index.
        INVALID_INDEX means "none of this role". Call route() once per beat; it decides on beat 0, and
        the later beats of the frame keep that decision. */
        template<ethertype_or_tag Tag, typename ReceiverPeers, typename SenderPeers>
        struct peer_dispatcher_t {
            static constexpr int HeaderOffset = getOffsetFromEthertype(Tag);

            // The next beat is beat 0 of a frame
            bool frameStart = true;
            typename ReceiverPeers::index_t receiver = ReceiverPeers::INVALID_INDEX;
            typename SenderPeers::index_t sender = SenderPeers::INVALID_INDEX;

            void route(const beat_t& beat) {
                #pragma HLS inline
                // Beat 0 of a frame: read the source MAC address (bytes 6-11) and frameType. Later beats
                // of the frame skip this block, so receiver and sender keep their values from beat 0
                if (frameStart) {
                    const MAC source = helpers::swapBytes<48>(beat.data, 95, 48);
                    const auto frameType = messages::header_t::unpack(
                        beat.data.range(HeaderOffset + messages::header_t::WIDTH - 1, HeaderOffset)
                    ).frameType;
                    const bool badFCS = beat.user;
                    const bool toReceiver =
                        badFCS || frameType == constants::FRAME_DATA || frameType == constants::FRAME_PROBE;
                    const bool toSender =
                        !badFCS && (frameType == constants::FRAME_CREDIT_ACK || frameType == constants::FRAME_NACK);
                    receiver = toReceiver
                        ? ReceiverPeers::getIndexFromMAC(source)
                        : typename ReceiverPeers::index_t(ReceiverPeers::INVALID_INDEX);
                    sender = toSender
                        ? SenderPeers::getIndexFromMAC(source)
                        : typename SenderPeers::index_t(SenderPeers::INVALID_INDEX);
                }
                frameStart = beat.last;
            }
        };

        /** Copy one frame from the stream of sources at runtime position `index` into egress, up to and
        including the beat with last set. Blocking: the copy waits for beats that have not arrived. */
        template<typename... Ts>
        void forwardFrameAt(unsigned index, hls::stream<beat_t>& egress, hls::stream<Ts>&... sources) {
            beat_t beat;
            do {
                #pragma HLS pipeline II=1
                beat = helpers::readStreamAt<beat_t>(index, sources...);
                egress.write(beat);
            } while (!beat.last);
        }

        /** Copies the outgoing frames of all connections of a CMAC port into egress, at most one whole
        frame per call, and writes one token to egressFrames per copied frame.
        Receivers/Senders -> frame_merger_t -> CMAC
        - ctrlSources: CREDIT_ACK and NACK frames, one stream per receiver connection.
        - frameSources: DATA and PROBE frames, two streams per sender connection (its frameBuffer and
          its probe builder).
        - CREDIT_ACK and NACK frames go first: if a stream of ctrlSources holds a beat, no DATA or
          PROBE frame is copied in that call.
        - Within each list, the streams take turns round robin.
        - soonFree (one stream per sender connection): 1 if every stream of ctrlSources and
          frameSources is empty, else 0. Written only when the value changes.
        Call the methods in this order in
        every call: selectCtrl(), selectFrame(), updateSoonFree(), forwardCtrl(), forwardFrame(). */
        template<size_t CtrlSources, size_t FrameSources>
        struct frame_merger_t {
            using ctrl_index_t = typename helpers::round_robin_selector_t<CtrlSources>::index_t;
            using frame_index_t = typename helpers::round_robin_selector_t<FrameSources>::index_t;

            helpers::round_robin_selector_t<CtrlSources> ctrlSelector;
            helpers::round_robin_selector_t<FrameSources> frameSelector;
            // Selected sources of this call. CtrlSources and FrameSources mean that none is selected
            ctrl_index_t ctrl = CtrlSources;
            frame_index_t frame = FrameSources;
            // Last value written to soonFree
            ap_uint<1> linkFree = 0;

            template<typename... Ts>
            void selectCtrl(hls::stream<Ts>&... ctrlSources) {
                #pragma HLS inline
                ctrl = ctrlSelector.select(ctrlSources...);
            }

            template<typename... Ts>
            void selectFrame(hls::stream<Ts>&... frameSources) {
                #pragma HLS inline
                frame = frameSelector.select(frameSources...);
            }

            template<typename... Ts>
            void updateSoonFree(hls::stream<Ts>&... soonFree) {
                #pragma HLS inline
                const ap_uint<1> isFree = ctrl == CtrlSources && frame == FrameSources;
                if (isFree != linkFree) {
                    helpers::writeAll(isFree, soonFree...);
                    linkFree = isFree;
                }
            }

            template<typename... Ts>
            void forwardCtrl(hls::stream<beat_t>& egress, hls::stream<bool, CMAC_BEAT_BUFFER>& egressFrames, hls::stream<Ts>&... ctrlSources) {
                #pragma HLS inline
                // CtrlSources > 0 removes the copy loop at compile time for a port without CTRL sources
                if (CtrlSources > 0 && ctrl != CtrlSources) {
                    forwardFrameAt(ctrl, egress, ctrlSources...);
                    egressFrames.write(true);
                    ctrlSelector.advancePast(ctrl);
                }
            }

            // Forwards only if no CTRL source was selected in this call
            template<typename... Ts>
            void forwardFrame(hls::stream<beat_t>& egress, hls::stream<bool, CMAC_BEAT_BUFFER>& egressFrames, hls::stream<Ts>&... frameSources) {
                #pragma HLS inline
                // FrameSources > 0 removes the copy loop at compile time for a port without frame sources
                if (FrameSources > 0 && ctrl == CtrlSources && frame != FrameSources) {
                    forwardFrameAt(frame, egress, frameSources...);
                    egressFrames.write(true);
                    frameSelector.advancePast(frame);
                }
            }
        };
    }
}
#endif  // LSP_COMMON_IO_UTILS_HPP
