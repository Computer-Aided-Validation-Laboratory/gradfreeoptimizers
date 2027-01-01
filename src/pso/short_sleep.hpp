/**
 * @file short_sleep.hpp
 * @author Lavya D. Ghanwat (Pizzaman2629)
 * @brief Sleep for much less than a millisecond, also on Windows.
 *
 * Used by worker processes that wait for the others (wait_for_iteration in pso_workers.hpp).
 *
 * @version 0.1
 * @date 2027-01-01
 *
 * @copyright Copyright (c) 2027
 *
 */

#pragma once
#include <chrono>

namespace pso_workers {

/**
 * @brief Pauses the calling thread for a short time, without using the core.
 *
 * On Linux and macOS this is std::this_thread::sleep_for. On Windows, sleep_for only wakes up with
 * the next tick of the system clock, up to 16 ms later. The high-resolution timer used here instead
 * wakes up after about 0.5 ms. It needs Windows 10 version 1803. On older versions, sleep only
 * offers the core to other programs and returns.
 *
 * An object holds one timer, so only one thread may use it.
 */
class ShortSleep {
public:
    ShortSleep();
    ~ShortSleep();
    ShortSleep(const ShortSleep&) = delete;
    ShortSleep& operator=(const ShortSleep&) = delete;

    /**
     * @brief Sleep for about this long, usually longer. On old versions of Windows it returns at
     * once, so check in a loop whether the wait is over.
     */
    void sleep(std::chrono::microseconds duration);

private:
    //Windows handle of the timer. Null on other systems, and if there is no such timer.
    void* timer {nullptr};
};

} //namespace pso_workers
