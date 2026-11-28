/******************************************************************************
 * Copyright (C) 2026, Paderborn University
 *
 * SPDX-License-Identifier: BSD-3-Clause
 *******************************************************************************
 * @brief	C simulation testbench of the instrumentation wrapper core.
 * @details
 *	Calls instrument() once per clock cycle together with a model of the
 *	instrumented accelerator: it accepts one input beat per cycle through a
 *	two-entry FIFO, stalls its input for SWITCH_STALL cycles whenever a frame
 *	selects another variant than the previous one (like a partial
 *	reconfiguration) and emits OLEN output beats per frame LAT cycles after the
 *	last input beat. The output words depend on the variant only, so every
 *	variant produces its own frame checksum.
 *
 *	Checked:
 *	  - the tUSER sequence of the round-robin schedule (sched_len == 0),
 *	  - the replay of the schedule table, its wrap-around, the restart at run
 *	    start and after a change of sched_len, the clamping to SCHED_MAX and the
 *	    return to the round robin,
 *	  - a constant tUSER within every frame, one checksum per variant and the
 *	    capabilities register.
 *
 *	The filled-in template (top_instrumentation_wrapper.cpp) is included, it
 *	defines the build parameters (ILEN, OLEN, TUSER_WIDTH, ...). Prints PASS or
 *	FAIL lines and returns the number of failed checks.
 *******************************************************************************/

#include <cstdint>
#include <cstdio>
#include <sys/wait.h>
#include <unistd.h>
#include <deque>
#include <map>
#include <utility>
#include <vector>

static bool  tb_finnix_full = false;
#define INSTRUMENTATION_FINNIX_FULL(s) (tb_finnix_full)
// The template is also compiled as the design source, rename its top function.
#define instrumentation_wrapper instrumentation_wrapper_tb_copy
#include "top_instrumentation_wrapper.cpp"
#undef instrumentation_wrapper

#ifndef LAT
#define LAT 7
#endif
#ifndef SWITCH_STALL
#define SWITCH_STALL 0
#endif

using  packed_t = ap_uint<TI::width + TUSER_WIDTH + 1>;

static unsigned  failures = 0;
static void check(bool const  ok, char const *const  what) {
	if(!ok) {
		failures++;
		std::printf("FAIL: %s\n", what);
	}
}

struct Frame {
	uint64_t  start;	// cycle the first input beat was generated
	unsigned  variant;	// tUSER of the frame
	uint64_t  done;		// cycle the instrumentation consumed the last output beat (0: pending)
};

class Tb {
public:
	// AXI-lite inputs
	ap_uint<32>  cfg = 0, seed = 1u << 16, avg_n = 4, mux_interval = 0;
	ap_uint<32>  sched_len = 0, sched_waddr = 0, sched_wdata = 0;
	// AXI-lite outputs
	ap_uint<32>  status, latency, interval, checksum, min_latency;
	ap_uint<32>  lat_sum_lo, lat_sum_hi, int_sum_lo, int_sum_hi, avg_fill;
	ap_uint<32>  run_cycles_lo, run_cycles_hi, run_frames, capabilities;

	uint64_t  cycle = 0;
	unsigned  switch_stall = SWITCH_STALL;
	std::vector<Frame>  frames;
	std::map<unsigned, uint32_t>  variant_checksum;

private:
	hls::stream<packed_t>  finnix;
	hls::stream<TO>  finnox;
	std::deque<packed_t>  in_q;	// two-entry FIFO in front of the accelerator
	unsigned  gen_beat = 0;		// beat of the generated frame
	// accelerator model
	unsigned  acc_beat = 0;
	int  acc_variant = -1;
	unsigned  stall = 0;
	struct Pending { uint64_t  ready; unsigned  variant; size_t  frame; };
	std::deque<Pending>  out_q;
	unsigned  out_beat = 0;
	size_t  acc_frame = 0;
	int  completing = -1;	// variant of the frame whose last output beat was written last cycle

public:
	void step() {
		tb_finnix_full = in_q.size() >= 2;
		instrument<PENDING, ILEN, OLEN, KO, AVG_N, TI, TO>(
			finnix, finnox, cfg, seed, avg_n, mux_interval,
			status, latency, interval, checksum, min_latency, lat_sum_lo, lat_sum_hi,
			int_sum_lo, int_sum_hi, avg_fill, run_cycles_lo, run_cycles_hi, run_frames,
			sched_len, sched_waddr, sched_wdata, capabilities
		);

		// The instrumentation consumed the last output beat of a frame in this cycle,
		// its checksum register now identifies the variant of that frame.
		if(completing >= 0) {
			uint32_t const  c = uint32_t(checksum) & 0xFFFFFF;
			auto const  it = variant_checksum.find(unsigned(completing));
			if(it == variant_checksum.end())  variant_checksum[unsigned(completing)] = c;
			else  check(it->second == c, "checksum differs between frames of one variant");
			completing = -1;
		}

		// capture the generated beat
		if(!finnix.empty()) {
			check(!tb_finnix_full, "write into a full input stream");
			packed_t const  beat = finnix.read();
			check(finnix.empty(), "more than one input beat per cycle");
			unsigned const  user = unsigned(beat(TI::width + TUSER_WIDTH - 1, TI::width));
			bool const  last = beat[TI::width + TUSER_WIDTH];
			if(gen_beat == 0)  frames.push_back(Frame{cycle, user, 0});
			else  check(frames.back().variant == user, "tUSER changes within a frame");
			check(last == (gen_beat == ILEN-1), "tLast not on the last beat of a frame");
			gen_beat = last? 0 : gen_beat + 1;
			in_q.push_back(beat);
		}

		// accelerator input
		if(stall > 0)  stall--;
		else if(!in_q.empty()) {
			packed_t const  beat = in_q.front();
			unsigned const  user = unsigned(beat(TI::width + TUSER_WIDTH - 1, TI::width));
			if(acc_beat == 0 && int(user) != acc_variant && acc_variant >= 0 && switch_stall > 0) {
				// reconfigure before the first beat of the frame is taken
				stall = switch_stall - 1;
				acc_variant = int(user);
			}
			else {
				acc_variant = int(user);
				in_q.pop_front();
				if(++acc_beat == ILEN) {
					acc_beat = 0;
					out_q.push_back(Pending{cycle + LAT, user, acc_frame++});
				}
			}
		}

		// accelerator output, consumed by the instrumentation in the next cycle
		if(!out_q.empty() && out_q.front().ready <= cycle) {
			Pending const  p = out_q.front();
			finnox.write(TO((p.variant + 1) * 29 + out_beat * 7 + 3));
			if(++out_beat == OLEN) {
				out_beat = 0;
				frames[p.frame].done = cycle + 1;
				completing = int(p.variant);
				out_q.pop_front();
			}
		}
		cycle++;
	}

	// Run until n more frames were generated.
	void run_frames_generated(size_t const  n) {
		size_t const  target = frames.size() + n;
		for(unsigned  guard = 0; frames.size() < target; guard++) {
			if(guard > 1000000) { check(false, "no progress"); return; }
			step();
		}
	}
	void run_cycles(unsigned const  n) { for(unsigned  i = 0; i < n; i++)  step(); }
	// Stop the generator and let all frames complete.
	void drain() {
		cfg = cfg & ~ap_uint<32>(1);
		for(unsigned  guard = 0; guard < 1000000; guard++) {
			step();
			if(in_q.empty() && out_q.empty() && gen_beat == 0 && acc_beat == 0 && stall == 0)  break;
		}
		run_cycles(4 * (LAT + OLEN) + 4);
	}
	void start() { cfg = cfg | ap_uint<32>(1); }
	// Register write by software: takes effect in the next cycle, a few cycles apart.
	void write(ap_uint<32> &reg, uint32_t const  value) { reg = value; run_cycles(3); }
	void program_schedule(std::vector<std::pair<unsigned, unsigned>> const &entries, uint32_t const  len) {
		write(sched_len, 0);
		for(size_t  i = 0; i < entries.size(); i++) {
			write(sched_waddr, 0);
			write(sched_wdata, (entries[i].first << 24) | (entries[i].second & 0xFFFFFF));
			write(sched_waddr, (1u << 31) | unsigned(i));
		}
		write(sched_waddr, 0);
		write(sched_len, len);
	}
};

static std::vector<unsigned> variants(Tb const &tb, size_t const  from, size_t const  to) {
	std::vector<unsigned>  v;
	for(size_t  i = from; i < to && i < tb.frames.size(); i++)  v.push_back(tb.frames[i].variant);
	return  v;
}

static void expect_sequence(
	Tb const &tb, size_t const  from, std::vector<unsigned> const &expected, char const *const  what
) {
	std::vector<unsigned> const  got = variants(tb, from, from + expected.size());
	bool const  ok = got == expected;
	if(!ok) {
		std::printf("  expected:");
		for(unsigned  x : expected)  std::printf(" %u", x);
		std::printf("\n  got:     ");
		for(unsigned  x : got)  std::printf(" %u", x);
		std::printf("\n");
	}
	check(ok, what);
}

// Replay a schedule table for n frames, starting at entry 0.
static std::vector<unsigned> replay(std::vector<std::pair<unsigned, unsigned>> const &s, size_t const  n) {
	std::vector<unsigned>  v;
	size_t  i = 0;
	while(v.size() < n) {
		unsigned const  cnt = s[i].second == 0? 1 : s[i].second;
		for(unsigned  k = 0; k < cnt && v.size() < n; k++)  v.push_back(s[i].first & ((1u << TUSER_WIDTH) - 1));
		i = (i + 1) % s.size();
	}
	return  v;
}

static void test_round_robin() {
	Tb  tb;
	tb.run_cycles(5);
	check(tb.capabilities == ((1u << 24) | (SCHED_MAX << 8) | NUM_TUSER_VALUES), "capabilities register");
	tb.write(tb.mux_interval, 2);
	tb.start();
	tb.run_frames_generated(5 * NUM_TUSER_VALUES);
	std::vector<unsigned>  expected;
	for(unsigned  i = 0; i < 5 * NUM_TUSER_VALUES; i++)  expected.push_back((i / 2) % NUM_TUSER_VALUES);
	expect_sequence(tb, 0, expected, "round robin with mux_interval 2");
	tb.drain();
	check(tb.run_frames == tb.frames.size(), "run_frames counts all completed frames");
	std::printf("round robin: %zu frames\n", tb.frames.size());
}

static void test_fixed_variant() {
	// mux_interval 0 and no schedule: always variant 0
	Tb  tb;
	tb.start();
	tb.run_frames_generated(10);
	expect_sequence(tb, 0, std::vector<unsigned>(10, 0), "mux_interval 0 stays at variant 0");
	tb.drain();
}

static void test_schedule() {
	Tb  tb;
	tb.mux_interval = 1;	// ignored while a schedule is active
	std::vector<std::pair<unsigned, unsigned>> const  s = {{2, 3}, {0, 0}, {1, 2}};
	tb.program_schedule(s, unsigned(s.size()));
	check(tb.frames.empty(), "no frames before the start");
	tb.start();
	tb.run_frames_generated(20);
	expect_sequence(tb, 0, replay(s, 20), "schedule replay with wrap-around");

	// stop in the middle of an entry, the next run starts at entry 0 again
	tb.drain();
	size_t  base = tb.frames.size();
	tb.start();
	tb.run_frames_generated(12);
	expect_sequence(tb, base, replay(s, 12), "schedule restarts at run start");

	// a single entry selects one variant for good
	tb.drain();
	tb.program_schedule({{1, 5}}, 1);
	base = tb.frames.size();
	tb.start();
	tb.run_frames_generated(15);
	expect_sequence(tb, base, std::vector<unsigned>(15, 1), "single entry holds its variant");

	// reprogramming while running: all frames after the sched_len change use the new table
	tb.program_schedule({{2, 1}, {1, 1}}, 2);
	size_t const  switch_frame = tb.frames.size();
	tb.run_frames_generated(10);
	// the frame in flight when sched_len changed may still use the old schedule
	size_t  first_new = switch_frame;
	while(first_new < tb.frames.size() && tb.frames[first_new].variant == 1)  first_new++;
	check(first_new <= switch_frame + 2, "new schedule takes effect at the next frame boundary");
	expect_sequence(tb, first_new, replay({{2, 1}, {1, 1}}, 6), "reprogrammed schedule replays from entry 0");

	// back to the round robin: restarts at variant 0
	tb.drain();
	tb.write(tb.sched_len, 0);
	tb.write(tb.mux_interval, 2);
	base = tb.frames.size();
	tb.start();
	tb.run_frames_generated(12);
	std::vector<unsigned>  rr;
	for(unsigned  i = 0; i < 12; i++)  rr.push_back((i / 2) % NUM_TUSER_VALUES);
	expect_sequence(tb, base, rr, "round robin restarts at 0 after a schedule");
	tb.drain();
	check(tb.run_frames == tb.frames.size() - base, "run_frames restarts at run start");
	std::printf("schedule: %zu frames\n", tb.frames.size());
}

static void test_schedule_clamp() {
	Tb  tb;
	std::vector<std::pair<unsigned, unsigned>>  s;
	for(unsigned  i = 0; i < SCHED_MAX; i++)  s.push_back({(i * 7 + 1) % NUM_TUSER_VALUES, 1 + i % 2});
	tb.program_schedule(s, 1000);
	tb.start();
	size_t  period = 0;
	for(auto const &e : s)  period += e.second;
	tb.run_frames_generated(2 * period + 3);
	expect_sequence(tb, 0, replay(s, 2 * period + 3), "sched_len above SCHED_MAX replays all entries");
	tb.drain();
}

static void test_checksums() {
	Tb  tb;
	tb.switch_stall = 50;
	tb.program_schedule({{0, 3}, {1, 2}, {2, 1}}, 3);
	tb.start();
	tb.run_frames_generated(30);
	tb.drain();
	check(tb.variant_checksum.size() == NUM_TUSER_VALUES, "every variant produced frames");
	for(auto const &a : tb.variant_checksum) {
		for(auto const &b : tb.variant_checksum) {
			if(a.first < b.first)  check(a.second != b.second, "variants have distinct checksums");
		}
		std::printf("variant %u: checksum 0x%06x\n", a.first, a.second);
	}
	check(tb.status == 0, "no timestamp overflow or underflow");
}

// C simulation has no reset: run every test in a child process that starts from
// the initial state of the static variables of instrument().
static unsigned run_isolated(char const *const  name, void (*const  test)()) {
	std::fflush(stdout);
	pid_t const  pid = fork();
	if(pid == 0) {
		test();
		std::fflush(stdout);
		_exit(failures > 255? 255 : int(failures));
	}
	int  wstatus = 0;
	if(pid < 0 || waitpid(pid, &wstatus, 0) != pid || !WIFEXITED(wstatus) || WEXITSTATUS(wstatus) != 0) {
		std::printf("FAIL: test %s\n", name);
		return  1;
	}
	std::printf("ok: test %s\n", name);
	return  0;
}

int main() {
	static_assert(NUM_TUSER_VALUES >= 3, "the testbench needs three variants");
	unsigned  failed = 0;
	failed += run_isolated("round_robin", test_round_robin);
	failed += run_isolated("fixed_variant", test_fixed_variant);
	failed += run_isolated("schedule", test_schedule);
	failed += run_isolated("schedule_clamp", test_schedule_clamp);
	failed += run_isolated("checksums", test_checksums);
	if(failed == 0)  std::printf("PASS\n");
	else  std::printf("FAIL: %u failed tests\n", failed);
	return  int(failed);
}
