#ifndef FIFO_H
#define FIFO_H

#include <CommunicationChannel.hpp>
#include <cstdint>
#include <limits>
#include <stop_token>

class FIFO : public CommunicationChannel {
    uint64_t maxUtil = 0;
    uint64_t currentUtil = 0;
    uint64_t maxSize = 0;
    uint64_t nextUtil = 0;
    // Pass-through latency in cycles: an item pushed in cycle t can be popped from cycle
    // t + latency on. 1 is the Q_srl behaviour; the consolidated fifo.sv takes 2 cycles in
    // its shift-register and LUTRAM styles (3 for block RAM, about 6 for URAM).
    unsigned latency = 1;
    // Items pushed in the current cycle / in the previous cycle. With latency 2 the latter
    // are in the FIFO (they count towards its capacity) but not yet visible at its output.
    uint64_t pushedNow = 0;
    uint64_t pushedLast = 0;
    uint64_t hidden() const { return latency > 1 ? pushedLast : 0; }
    uint64_t cyclesUntilExpectedFirstValid = std::numeric_limits<uint64_t>::max();
    uint64_t initialCyclesUntilExpectedFirstValid = std::numeric_limits<uint64_t>::max();

     public:
    FIFO(uint64_t size = std::numeric_limits<uint64_t>::max(), unsigned latency = 1);
    ~FIFO();

    void update(bool incomingValid, bool incomingReady);
    bool toggleClock();
    virtual bool getInputReady(std::stop_token stoken = {}) noexcept override;
    virtual bool getOutputValid(std::stop_token stoken = {}) noexcept override;
    bool isEmpty() const;
    void reset(uint64_t size = std::numeric_limits<uint64_t>::max());
    void setCyclesUntilExpectedFirstValid(uint64_t cycles);
    uint64_t getCyclesUntilFirstValid() const;
    void setMaxSize(const uint64_t size);
    void setLatency(unsigned cycles);
    unsigned getLatency() const;
    uint64_t getMaxSize() const;
    uint64_t getSpaceLeft() const;
    uint64_t getMaxUtil() const;
    void increaseCounter(const uint64_t count);

    // NOTE: User needs to ensure proper ordering. No runtime enforcement of order.
    virtual void setInputValid(bool incomingValid, std::stop_token stoken = {}) override;
    virtual void setOutputReady(bool incomingReady, std::stop_token stoken = {}) override;
    uint64_t size() const;
};

#endif /* FIFO_H */
