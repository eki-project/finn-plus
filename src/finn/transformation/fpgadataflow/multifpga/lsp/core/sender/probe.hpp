#ifndef LSP_SENDER_PROBE_HPP
#define LSP_SENDER_PROBE_HPP

#include "common.hpp"
#include "constants.hpp"
#include "frame_buffer.hpp"
#include "frame_closer.hpp"
#include "helpers.hpp"
#include "stream_gate.hpp"
#include <ap_int.h>
#include <cstdint>
#include <hls_stream.h>

namespace lsp {
    namespace sender {
        using namespace helpers;
        using namespace utils;

        /* What a PROBE reports: the sender's next FSN and the streams stalled by credit. The state of the
        last PROBE is kept, so that a PROBE is sent once per state and repeated only by the probe timeout. */
        template<int Streams>
        struct probe_state_t {
            fsn_t fsn = 0;
            ap_uint<Streams> blockedBits = 0;

            bool operator==(const probe_state_t& other) const {
                #pragma HLS inline
                return fsn == other.fsn && blockedBits == other.blockedBits;
            }
            bool operator!=(const probe_state_t& other) const {
                #pragma HLS inline
                return !(*this == other);
            }

            /* True if a PROBE reporting this state should start, given the state of the last PROBE in
            `probed`. Two triggers:
            - Idle: the planner is idle while frames are unacknowledged or streams stalled. Fires once per
              new state, and again once `timedOut` if the state is unchanged.
            - Ring pressure: the frameBuffer's fill level crossed its threshold upwards.
            Neither fires during a replay: the frames behind fbInfo.fsn are not sent yet, so a PROBE would
            only cause a NACK. */
            bool triggersProbe(
                const probe_state_t& probed,
                const fb_probe_info_t& fbInfo,
                bool plannerIdle,
                bool timedOut,
                bool ringPressurePending
            ) const {
                #pragma HLS inline
                const bool canProbe = !fbInfo.replayActive;
                // True if the sender waits for an answer while no DATA frame goes out that could ask for it
                const bool waitsForAnswer = canProbe && plannerIdle && (fbInfo.outstandingACK || blockedBits != 0);
                const bool idleTrigger = waitsForAnswer && (*this != probed || timedOut);
                const bool ringPressureTrigger = canProbe && ringPressurePending;
                return idleTrigger || ringPressureTrigger;
            }
        };

        /* Checks for blocks and stalls, sends out PROBE frames if needed. Receives "blocked" status messages
        from stream_gate_t. ProbeTimeout is the number of calls after which a PROBE whose state is
        unchanged is sent again. */
        template <uint64_t SourceMAC, uint64_t TargetMAC, utils::ethertype_or_tag Tag, int ProbeTimeout, int... Ws>
        struct probe_builder_t {
            static constexpr int Streams = sizeof...(Ws);
            static_assert(Streams > 0, "The probe builder needs at least one stream!");
            static_assert(ProbeTimeout > 0, "The probe timeout must be at least one call");
            static constexpr int BlockedSegmentHeaderWidth = messages::data_segment_t<64>::HEADER_WIDTH;
            static constexpr int L2Chunks = l2HeaderChunks(Tag);
            // Chunks of the L2 and LSP headers in beat 0; the BLOCKED reports follow behind them
            static constexpr int HeaderChunks = L2Chunks + 1;

            /* Contains the newest blocked state per Stream. */
            // Cycle N
            bool blocked[Streams] = {};
            ap_uint<Streams> blockedBits = 0;
            // Cycle N-2
            ap_uint<constants::STREAM_ID_WIDTH> blockedCount = 0;
            ap_uint<constants::STREAM_ID_WIDTH> compactedBlockedStreamIDs[Streams];
            ap_uint<Streams> compatedBlockedStreamIDsValids = 0;
            // The blockedBits the compacted reports were built from
            ap_uint<Streams> compactedBlockedBits = 0;

            /* Trigger state */
            // State of the last PROBE started
            probe_state_t<Streams> probedState;
            // Calls since the last PROBE started, saturating at ProbeTimeout
            ap_uint<clog2(1 + ProbeTimeout)> callsSinceProbe = 0;
            // Set when a frameBuffer message with ringPressure arrives, cleared when a PROBE starts
            bool ringPressurePending = false;

            /* Newest state of the frameBuffer; frameBufferInfo.fsn is the FSN the PROBE carries. */
            fb_probe_info_t frameBufferInfo;

            /* Whether the planner has no data and isn't constructing a beat. */
            bool plannerIdle = true;

            /* Mark whether we are currently constructing a PROBE.
            During construction, we cannot build new compacted entries (but can accept new blocked stream
            messages). */
            bool probePending = false;

            /* Beat construction state */
            bool newFrame = true;
            ap_uint<clog2(1 + Streams)> currentChunk = 0;
            ap_uint<clog2(1 + Streams)> remainingChunks = 0;

            // `writeSuccess` tells whether we could write. If not, we dont advance the beat construction.
            // This is done so that we dont need a blocking write, so that we can still accept new data during PROBE
            // construction.
            beat_t currentBeat;
            bool writeSuccess = true;

            /* Store the state that the last PROBE was sent for, so we don't repeatedly send. */

            /* Read from all blocked streams, and only change if there was a new message. */
            void updateBlocked(hls::stream<bool> blockedStreams[Streams]) {
                #pragma HLS inline
                for (int i = 0; i < Streams; i++) {
                    #pragma HLS unroll
                    bool newBlocked;
                    if (blockedStreams[i].read_nb(newBlocked)) {
                        blocked[i] = newBlocked;
                        blockedBits[i] = newBlocked;
                    }
                }
            }

            /* Compact the stream IDs that are valid. `compactedBlockedStreamIDs` (+ valids) then
            contains the packet stream IDs. Since a BLOCKED segment header needs nothing else (all 0 otherwise)
            this suffices to build the segment header. */
            void compactBlockedStreamIDs() {
                #pragma HLS inline
                // This array should be const initialized by HLS...
                ap_uint<constants::STREAM_ID_WIDTH> streamIDs[Streams];
                for (int s = 0; s < Streams; s++) {
                    #pragma HLS unroll
                    streamIDs[s] = s;
                }
                scatter(
                    streamIDs,
                    blockedBits,
                    compactedBlockedStreamIDs,
                    compatedBlockedStreamIDsValids
                );
            }

            /* Take over the newest frameBuffer state, if one arrived. Returns true if one arrived. */
            bool updateFrameBufferInfo(hls::stream<fb_probe_info_t>& fbInfo) {
                #pragma HLS inline
                fb_probe_info_t info;
                const bool arrived = fbInfo.read_nb(info);
                if (arrived) {
                    frameBufferInfo = info;
                    if (info.ringPressure) {
                        ringPressurePending = true;
                    }
                }
                return arrived;
            }

            /* Construct a new beat. Keeps state and sets tlast. */
            beat_t constructProbeBeat() {
                #pragma HLS inline
                const bool firstBeat = newFrame;
                // BLOCKED reports that fit into this beat
                const int capacity = firstBeat ? constants::CHUNKS_PER_BEAT - HeaderChunks : constants::CHUNKS_PER_BEAT;
                const ap_uint<clog2(1 + Streams)> remaining
                    = firstBeat ? ap_uint<clog2(1 + Streams)>(blockedCount) : remainingChunks;
                const ap_uint<clog2(1 + Streams)> startChunk = firstBeat ? ap_uint<clog2(1 + Streams)>(0) : currentChunk;

                beat_t beat;
                beat.data = 0;
                ap_uint<constants::BEAT_WIDTH> payload = 0;

                // Build L2 and LSP headers
                if (firstBeat) {
                    beat.data = utils::ethernetHeader<Tag, SourceMAC, TargetMAC>();
                    chunk(beat.data, L2Chunks) = messages::header_t::make(
                        constants::FRAME_PROBE, frameBufferInfo.fsn, blockedCount
                    ).pack();
                }

                // True if all remaining BLOCKED reports fit into this beat, which then is the frame's last
                const bool fits = remaining <= capacity;
                const ap_uint<clog2(1 + Streams)> chunksThisIteration
                    = fits ? remaining : ap_uint<clog2(1 + Streams)>(capacity);

                currentChunk = startChunk + chunksThisIteration;
                remainingChunks = remaining - chunksThisIteration;

                // Set beat metadata
                beat.keep_all();
                beat.user = 0;
                beat.last = fits;
                newFrame = fits;

                // Report i of this beat goes into payload chunk i. Every report below blockedCount is valid,
                // since blockedCount and the compacted reports come from the same blockedBits.
                for (int i = 0; i < constants::CHUNKS_PER_BEAT; i++) {
                    #pragma HLS unroll
                    if (i < chunksThisIteration) {
                        chunk(payload, i) = messages::data_segment_t<64>{
                            compactedBlockedStreamIDs[startChunk + i], 0, 0, 0, 0
                        }.packHeader();
                    }
                }

                // Beat 0 has the headers in its first HeaderChunks chunks. Two constant shifts and a select,
                // since a shift by a runtime amount would become a barrel shifter.
                beat.data |= firstBeat
                    ? ap_uint<constants::BEAT_WIDTH>(payload << (HeaderChunks * constants::CHUNK_SIZE_BITS))
                    : payload;
                return beat;
            }

            /* Update Idle status from the planner. */
            void updatePlannerIdle(
                hls::stream<bool> &plannerIdleStream
            ) {
                bool t;
                if (plannerIdleStream.read_nb(t)) {
                    plannerIdle = t;
                }
            }

            /* Every cycle accept new blocked entries, expected FSN, etc.
            From this decide whether we need to build a probe. If so, the beats are sent out via `probeOut`. */
            // blocked is an array parameter, not an array reference: the hls::task model of C simulation
            // passes a stream array as a pointer
            void run(
                hls::stream<bool> blocked[Streams],
                hls::stream<bool> &plannerIdleStream,
                hls::stream<fb_probe_info_t> &fbInfo,
                hls::stream<beat_t> &probeOut
            ) {
                #pragma HLS pipeline II=1
                // Registers, not a RAM: compactBlockedStreamIDs() writes every element of
                // compactedBlockedStreamIDs in one call, and constructProbeBeat() reads up to
                // constants::CHUNKS_PER_BEAT of them in the next call
                #pragma HLS array_partition variable=compactedBlockedStreamIDs complete
                // The state a PROBE started now would report. compactedBlockedBits, not blockedBits: these are
                // the streams whose reports constructProbeBeat() writes.
                probe_state_t<Streams> currentState;
                currentState.fsn = frameBufferInfo.fsn;
                currentState.blockedBits = compactedBlockedBits;

                const bool timedOut = callsSinceProbe == ProbeTimeout;
                const bool startProbe = !probePending && currentState.triggersProbe(
                    probedState, frameBufferInfo, plannerIdle, timedOut, ringPressurePending
                );

                // Start a probe if either we timed out on a previous PROBE (and need to resend it)
                // or if the state of the sender requires a PROBE to be sent
                if (startProbe) {
                    probedState = currentState;
                    callsSinceProbe = 0;
                    ringPressurePending = false;
                } else if (!timedOut) {
                    callsSinceProbe++;
                }

                // Send probe beat. We only need the current state (FSN, blocked entries, etc.) for the first beat
                // so we can accept new data while the frame is being built. Only the compacted headers cannot
                // be changed during construction.
                if (startProbe || probePending) {
                    if (writeSuccess) {
                        currentBeat = constructProbeBeat();
                    }
                    writeSuccess = probeOut.write_nb(currentBeat);
                    // Pending until the last beat is written, also if the first write fails
                    probePending = !(writeSuccess && currentBeat.last);
                }

                // Compacted reports and their count, both from the blockedBits of the previous call, so
                // that payloadChunks always matches the reports. Frozen while a PROBE is pending.
                if (!probePending) {
                    compactBlockedStreamIDs();
                    blockedCount = popcount(blockedBits);
                    compactedBlockedBits = blockedBits;
                }

                updateFrameBufferInfo(fbInfo);
                updateBlocked(blocked);
                updatePlannerIdle(plannerIdleStream);
            }

        };
    }
}

#endif
