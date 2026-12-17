#pragma once

#include <chrono>

namespace tinyllm {

class Stopwatch {
public:
    using Clock = std::chrono::steady_clock;

    Stopwatch() : start_(Clock::now()) {}

    void restart() { start_ = Clock::now(); }

    double elapsed_ms() const {
        return std::chrono::duration<double, std::milli>(Clock::now() - start_).count();
    }
    double elapsed_us() const {
        return std::chrono::duration<double, std::micro>(Clock::now() - start_).count();
    }

private:
    Clock::time_point start_;
};

template <typename Fn>
double time_ms(Fn&& fn) {
    Stopwatch sw;
    fn();
    return sw.elapsed_ms();
}

}
