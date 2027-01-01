/**
 * @file short_sleep.cpp
 * @author Lavya D. Ghanwat (Pizzaman2629)
 * @brief See short_sleep.hpp. The only file that includes windows.h, whose macros would otherwise
 * affect the rest of the code.
 * @version 0.1
 * @date 2027-01-01
 *
 * @copyright Copyright (c) 2027
 *
 */

#include "short_sleep.hpp"
#include <thread>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

//Missing in older Windows headers.
#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif
#endif

namespace pso_workers {

#ifdef _WIN32

ShortSleep::ShortSleep(){
    //Returns null if this version of Windows has no high-resolution timers.
    timer = CreateWaitableTimerExW(
        nullptr,
        nullptr,
        CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
        TIMER_MODIFY_STATE | SYNCHRONIZE
    );
}


ShortSleep::~ShortSleep(){
    if(timer != nullptr){
        CloseHandle(timer);
    }
}


void ShortSleep::sleep(std::chrono::microseconds duration){
    //In units of 100 ns. Negative means from now on, positive would be a point in time.
    LARGE_INTEGER due_time;
    due_time.QuadPart = -10 * static_cast<LONGLONG>(duration.count());

    const bool is_set {
        timer != nullptr && SetWaitableTimer(timer, &due_time, 0, nullptr, nullptr, FALSE) != 0
    };
    if(is_set){
        WaitForSingleObject(timer, INFINITE);
    }
    else{
        std::this_thread::yield();
    }
}

#else

ShortSleep::ShortSleep() = default;
ShortSleep::~ShortSleep() = default;


void ShortSleep::sleep(std::chrono::microseconds duration){
    std::this_thread::sleep_for(duration);
}

#endif

} //namespace pso_workers
