// CTRL controller (controller_tx) of the LSP receiver kernel: builds the CTRL frames (CREDIT_ACK,
// NACK) of all connections from their CTRL status and sends them back through the CMAC.
#ifndef LSP_RECEIVER_CONTROLLER_TX_HPP
#define LSP_RECEIVER_CONTROLLER_TX_HPP

#include "common.hpp"
#include "constants.hpp"
#include "helpers.hpp"
#include "utils.hpp"

namespace lsp {
    namespace receiver {
        using namespace messages;
        using namespace helpers;
        using namespace constants;
        using namespace utils;

        enum controller_tx_status : unsigned char {
            IDLE,
            SENDING_ACK
        };

        /** Construct a NACK. Since a NACK only contains an ethernet header and the LSP header,
        it always fits into a one-beat-frame. */
        template<
            uint64_t SourceMAC,
            uint64_t TargetMAC,
            ethertype_or_tag Tag
        >
        beat_t constructNACK(ap_uint<FSN_WIDTH> expectedFSN) {
            auto data = ethernetHeader<Tag, SourceMAC, TargetMAC>();
            auto offset = getOffsetFromEthertype(Tag);
            auto header = header_t();
            header.frameSequenceNumber = expectedFSN;
            header.frameType = FRAME_NACK;
            header.flags = 0;
            header.payloadChunks = 0;
            header.version = CURRENT_VERSION;
            data.range(offset - 1 + header_t::WIDTH, offset) = header.pack();
            beat_t beat;
            beat.data = data;
            beat.user = 0;
            beat.last = 1;
            beat.strb = -1;
            beat.keep_all();
            return beat;
        }


        /** Construct both L2 header and LSP header for an ACK frame. The rest of the data is 0ed. */
        template<
            int Streams,
            size_t FrameWidthBits,
            uint64_t SourceMAC,
            uint64_t TargetMAC,
            ethertype_or_tag Tag
        >
        ap_uint<BEAT_WIDTH> constructACKHeader(ctrl_status_t<Streams>& currentStatus) {
            auto data = ethernetHeader<Tag, SourceMAC, TargetMAC>();
            auto offset = getOffsetFromEthertype(Tag);
            auto header = header_t();
            header.frameSequenceNumber = currentStatus.expectedFSN;
            header.frameType = FRAME_CREDIT_ACK;
            header.flags = 0;
            // The greedy algorithm either stores all updates in one frame (1) or as much as the frame can fit (2).
            // Saturate before narrowing: the count of changed streams can exceed the frame's capacity,
            // and only a value up to the capacity fits into record_count_t
            constexpr size_t Capacity = creditRecordsPerFrame<FrameWidthBits, Tag>();
            using record_count_t = ap_uint<clog2(1 + Capacity)>;
            const auto changedCount = popcount(currentStatus.changed);
            const record_count_t records = (changedCount > Capacity) ? record_count_t(Capacity) : record_count_t(changedCount);
            header.payloadChunks = credit_record_t::WIDTH * records / CHUNK_SIZE_BITS;
            header.version = CURRENT_VERSION;
            data.range(offset - 1 + header_t::WIDTH, offset) = header.pack();
            return data;
        }


        /** Perform stream compaction / array packing on the changed
        credit limits of the given status. Modifies the used status fields.
        Note that this may need be to called multiple times.

        Returns whether the frame is sent completely.
        */
        template<
            int Streams,
            size_t FrameWidthBits,
            uint64_t SourceMAC,
            uint64_t TargetMAC,
            ethertype_or_tag Tag
        >
        bool sendACKBeat(hls::stream<beat_t> &toCMAC, ctrl_status_t<Streams>& status) {
            constexpr int IndexWidth = clog2(1 + Streams);
            constexpr size_t Capacity = creditRecordsPerFrame<FrameWidthBits, Tag>();
            constexpr int FirstBeatOffset = getOffsetFromEthertype(Tag) + header_t::WIDTH;
            constexpr int SlotsInBeat = CREDITS_PER_BEAT;
            constexpr int SlotsInFirstBeat = creditsPerBeat(getOffsetFromEthertype(Tag), true);
            static_assert(
                Capacity <= SlotsInFirstBeat + (FrameWidthBits / BEAT_WIDTH - 1) * SlotsInBeat,
                "The frame's records must fit into its beats"
            );
            constexpr int SlotWidth = clog2(1 + Capacity + SlotsInBeat);
            static ap_uint<IndexWidth> indices[Streams];
            #pragma HLS array_partition variable=indices complete
            static ap_uint<IndexWidth> total = 0;

            // Copy of the changed status bits only for this frame
            static ap_uint<Streams> frameChanged;

            // Bookkeeping on where we are in the frame
            static bool firstBeat = true;
            static ap_uint<SlotWidth> firstSlot = 0;
            #pragma HLS reset variable=firstBeat
            #pragma HLS reset variable=firstSlot

            // Perform a prefix sum over the valid/changed entries
            if (firstBeat) {
                frameChanged = status.changed;
                makePrefixIndexSum(status.changed, indices);
                total = popcount(status.changed);
            }

            // Prepare a beat to put the credit updates into
            beat_t beat;
            beat.keep_all();
            beat.strb = -1;
            beat.user = 0;
            beat.last = 0;
            beat.data = 0;

            // If we are at the start of a frame, construct a header first
            if (firstBeat) {
                beat.data = constructACKHeader<Streams, FrameWidthBits, SourceMAC, TargetMAC, Tag>(status);
                status.ackImmediately = false;
            }


            // In here we store the packed credit updates
            ap_uint<BEAT_WIDTH> creditRecords = 0;

            // Mask that remembers which credit updates were sent. After sending updates the status
            ap_uint<Streams> sent = 0;

            const ap_uint<SlotWidth> endSlot = firstSlot + (firstBeat ? SlotsInFirstBeat : SlotsInBeat);

            // Loop through all slots in parallel and assign them their credit record
            for (int currentSlot = 0; currentSlot < SlotsInBeat; currentSlot++) {
                #pragma HLS unroll
                ap_uint<credit_record_t::WIDTH> credit = 0;

                // Calculate the slot to write into
                const ap_uint<SlotWidth> overallCurrentSlot = firstSlot + currentSlot;

                // Write if the slots fit
                if ((!firstBeat || currentSlot < SlotsInFirstBeat) && overallCurrentSlot < Capacity) {
                    for (int stream = 0; stream < Streams; stream++) {
                        #pragma HLS unroll
                        if (frameChanged[stream] && indices[stream] == overallCurrentSlot) {
                            credit |= credit_record_t{stream, status.limit[stream]}.pack();
                            sent[stream] = 1;
                        }
                    }
                    creditRecords.range(
                        (currentSlot + 1) * credit_record_t::WIDTH - 1,
                        currentSlot * credit_record_t::WIDTH
                    ) = credit;
                }
            }
            // Update all credit changed fields in parallel
            status.changed &= ~sent;

            // Write data into the actual beat
            const bool isLast = (endSlot >= total) || (endSlot >= Capacity);
            beat.data |= firstBeat ? (creditRecords << FirstBeatOffset) : creditRecords;

            // Update slots and beat flags
            firstBeat = isLast;
            firstSlot = firstBeat ? ap_uint<SlotWidth>(0) : endSlot;

            // Finished when this beat holds the last changed record or the frame's last record
            beat.last = isLast;

            // Write into output FIFO
            toCMAC.write(beat);
            return isLast;
        }



        /** Read the requests from the connection stream. A NACK is a single beat and is sent at once.
        For an ACK, the first beat is sent at once, and the FSM stays in SENDING_ACK until the frame's
        last beat is sent, one beat per call. A new status is read at any time and merged in the
        next call; streams that change during an ACK frame go into the next frame.
        */
        template<
            int Streams,
            unsigned int NACK_REPEAT_INTERVAL,
            uint64_t SourceMAC,
            uint64_t TargetMAC,
            ethertype_or_tag Tag
        >
        void controllerTX(
            hls::stream<ctrl_status_t<Streams>>& controllerInStream,
            hls::stream<beat_t>& toCMAC
        ) {
#pragma HLS pipeline II=1
            static ctrl_status_t<Streams> status;
            static ctrl_status_t<Streams> incoming;
            static bool incomingValid = false;
            static ap_uint<clog2(1 + NACK_REPEAT_INTERVAL)> nackTimer = 0;
            static controller_tx_status fsmState = IDLE;
            static ap_uint<FSN_WIDTH> lastNACKFSN = 0;
            static bool nackFSNDiffers = false;
            // A reset drops pending ACKs, NACKs and credit updates and restarts the FSM and the NACK timer
#pragma HLS reset variable=status
#pragma HLS reset variable=incomingValid
#pragma HLS reset variable=nackTimer
#pragma HLS reset variable=fsmState
#pragma HLS reset variable=lastNACKFSN
#pragma HLS reset variable=nackFSNDiffers


            const bool timeForUpdate = !status.ackImmediately && !status.nackImmediately && fsmState!= controller_tx_status::SENDING_ACK && status.changed != 0;
            const bool needToSendAckBeat = status.ackImmediately || fsmState == controller_tx_status::SENDING_ACK;

            // NACK if we have to (either via a timeout or because parseBeat requested it)
            // Cannot NACK during ACK sending, because that would interrupt the frame - we have to wait until the ACK is sent.
            // nackTimer <= 1 before the decrement equals nackTimer == 0 after it, so check and decrement run in parallel
            const bool sendNACK = (nackFSNDiffers || nackTimer <= 1) && status.nackImmediately && fsmState != controller_tx_status::SENDING_ACK;
            if (sendNACK) {
                beat_t nack = constructNACK<SourceMAC, TargetMAC, Tag>(status.expectedFSN);
                toCMAC.write(nack);
            } else if (timeForUpdate || needToSendAckBeat) {
                bool isDone = sendACKBeat<
                    Streams,
                    maxFullBeatFrameWidth<Tag>(),
                    SourceMAC,
                    TargetMAC,
                    Tag
                >(toCMAC, status);
                if (!isDone) {
                    fsmState = controller_tx_status::SENDING_ACK;
                } else {
                    if (status.changed == 0) {
                        fsmState = controller_tx_status::IDLE;
                    }
                }
            }

            // Restart the timer on a NACK, otherwise count down (gives a cycle count iff II=1)
            if (sendNACK) {
                nackTimer = NACK_REPEAT_INTERVAL;
            } else if (nackTimer != 0) {
                nackTimer--;
            }

            // Whether the next call's expectedFSN differs from the last NACKed FSN. Only uses values
            // that are known early (not the merged status), so the compare runs parallel to the merge.
            // Without a merge, expectedFSN stays: the flag only changes if this call sent a NACK for it
            const ap_uint<FSN_WIDTH> nackedFSN = sendNACK ? status.expectedFSN : lastNACKFSN;
            if (incomingValid) {
                nackFSNDiffers = incoming.expectedFSN != nackedFSN;
            } else if (sendNACK) {
                nackFSNDiffers = false;
            }
            lastNACKFSN = nackedFSN;

            // Merge the status read in the previous call. This comes after sendACKBeat cleared the
            // sent streams, so a newer update of a just sent stream stays marked as changed
            if (incomingValid) {
                status.takeNewer(incoming);
            }

            // Read the newest status (nonblocking) at any time. It is merged in the next call; a
            // running ACK frame keeps its streams (frameChanged), new changes go into the next frame
            incomingValid = controllerInStream.read_nb(incoming);
        }
    }
}
#endif  // LSP_RECEIVER_CONTROLLER_TX_HPP
