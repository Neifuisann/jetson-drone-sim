// Host test of the PB04 BAMU frame parser (PX4-Autopilot/src/drivers/optical_flow/pb04/pb04_parser.hpp).
//
//   g++ -std=c++14 -Wall -Wextra -I PX4-Autopilot/src/drivers/optical_flow/pb04
//   real/firmware/px4_kakuteh7/pb04_test/test_pb04_parser.cpp -o /tmp/t && /tmp/t
//
// Frame 1 is the example from the spec (PB04 规格书 V1.1.5, 5.1.2). The others are built here.
#include "pb04_parser.hpp"
#include <cstdio>
#include <cstring>
#include <vector>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

static std::vector<uint8_t> make(int32_t fx, int32_t fy, uint16_t ts, uint16_t mm, uint8_t valid, uint8_t conf)
{
	std::vector<uint8_t> f(18);
	f[0] = 0xFE; f[1] = 0x0E;
	memcpy(&f[2], &fx, 4); memcpy(&f[6], &fy, 4);   // host is little endian like the module
	memcpy(&f[10], &ts, 2); memcpy(&f[12], &mm, 2);
	f[14] = valid; f[15] = conf;
	uint8_t x = 0;
	for (int i = 2; i <= 15; i++) x ^= f[i];
	f[16] = x; f[17] = 0x55;
	return f;
}

static int feed(pb04::Parser &p, const std::vector<uint8_t> &bytes, std::vector<pb04::Frame> &out)
{
	int n = 0;
	for (uint8_t c : bytes) {
		pb04::Frame f;
		if (p.parse(c, f)) { out.push_back(f); n++; }
	}
	return n;
}

int main()
{
	// 1. spec example
	{
		const std::vector<uint8_t> ex = {0xFE, 0x0E, 0x02, 0x00, 0x00, 0x00, 0xFE, 0xFF, 0x00, 0x00,
						 0x20, 0x4E, 0xFD, 0x09, 0xF5, 0x00, 0x6C, 0x55};
		pb04::Parser p; std::vector<pb04::Frame> out;
		CHECK(feed(p, ex, out) == 1);
		CHECK(out[0].flow_x_urad == 2);
		CHECK(out[0].flow_y_urad == 65534);   // as int32 (spec layout); would be -2 if really int16
		CHECK(out[0].timespan_us == 20000);
		CHECK(out[0].distance_mm == 2557);
		CHECK(out[0].valid == 245);
		CHECK(out[0].confidence == 0);
		CHECK(memcmp(p.raw(), ex.data(), 18) == 0);
	}
	// 2. negative int32 values, no-return range
	{
		pb04::Parser p; std::vector<pb04::Frame> out;
		CHECK(feed(p, make(-123456, 98765, 19987, 5000, 0, 87), out) == 1);
		CHECK(out[0].flow_x_urad == -123456 && out[0].flow_y_urad == 98765);
		CHECK(out[0].distance_mm == 5000 && out[0].valid == 0 && out[0].confidence == 87);
	}
	// 3. junk text (module's "<Ready Agreement:BAMU>" reply), then two frames back to back
	{
		pb04::Parser p; std::vector<pb04::Frame> out;
		const char *txt = "<Ready Agreement:BAMU>\r\n";
		std::vector<uint8_t> s(txt, txt + strlen(txt));
		auto a = make(1, 2, 3, 4, 245, 100), b = make(5, 6, 7, 8, 245, 50);
		s.insert(s.end(), a.begin(), a.end()); s.insert(s.end(), b.begin(), b.end());
		CHECK(feed(p, s, out) == 2);
		CHECK(out[1].flow_x_urad == 5 && out[1].confidence == 50);
		CHECK(p.bad_frames() == 0);
	}
	// 4. bad checksum dropped, next frame still parsed
	{
		pb04::Parser p; std::vector<pb04::Frame> out;
		auto a = make(10, 20, 30, 40, 245, 99); a[16] ^= 0x01;
		auto b = make(11, 21, 31, 41, 245, 98);
		a.insert(a.end(), b.begin(), b.end());
		CHECK(feed(p, a, out) == 1);
		CHECK(out[0].flow_x_urad == 11);
		CHECK(p.bad_frames() == 1);
	}
	// 5. frame cut short (byte lost): the rest is dropped, parser resyncs on later frames
	{
		pb04::Parser p; std::vector<pb04::Frame> out;
		auto a = make(10, 20, 30, 40, 245, 99); a.erase(a.begin() + 7);
		std::vector<uint8_t> s = a;
		for (int k = 0; k < 3; k++) { auto b = make(100 + k, 0, 20000, 500, 245, 90); s.insert(s.end(), b.begin(), b.end()); }
		feed(p, s, out);
		CHECK(out.size() >= 2);               // the frame overlapping the cut one may be lost
		CHECK(out.back().flow_x_urad == 102);
	}
	// 6. 0xFE as a length byte (e.g. 0xFE 0xFE 0x0E ...): restart on the second 0xFE
	{
		pb04::Parser p; std::vector<pb04::Frame> out;
		std::vector<uint8_t> s = {0xFE};
		auto b = make(7, 8, 9, 10, 245, 77); s.insert(s.end(), b.begin(), b.end());
		CHECK(feed(p, s, out) == 1);
		CHECK(out[0].flow_x_urad == 7);
	}
	// 7. split feed (one byte per read) gives the same result
	{
		pb04::Parser p; std::vector<pb04::Frame> out;
		auto a = make(-1, -1, 20000, 1234, 245, 64);
		for (uint8_t c : a) { std::vector<uint8_t> one = {c}; feed(p, one, out); }
		CHECK(out.size() == 1 && out[0].flow_x_urad == -1 && out[0].distance_mm == 1234);
	}
	printf(fails ? "%d FAILED\n" : "all passed\n", fails);
	return fails ? 1 : 0;
}
