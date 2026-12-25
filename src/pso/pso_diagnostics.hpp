/**
 * @file pso_diagnostics.hpp
 * @author Lavya D. Ghanwat (Pizzaman2629)
 * @brief Everything a PSO run reports: timings, console output and output files.
 *
 * Kept out of the optimizer loop in pso.hpp, so that the loop reads as the algorithm:
 *  - PSODiagnostics: time spent in each section of a run, returned in PSOResult.
 *  - Console output: start banner, progress lines, diagnostics lines, end summary and the final
 *    diagnostics table.
 *  - Output files in <run_dir>/<optimizer_dir>/: history.csv and domain.csv (save_history),
 *    loss.csv (save_loss).
 *
 * None of this changes what the optimizer computes.
 *
 * @version 0.1
 * @date 2026-12-10
 *
 * @copyright Copyright (c) 2026
 *
 */

#pragma once
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

struct PSOSettings;  //pso.hpp


/**
 * @brief Time spent in each section of a run.
 *
 * The wall times (all *_s fields except the thread times) are always measured, they cost a couple
 * of clock reads per iteration. The per-call thread times are only measured with diagnostics on,
 * because they need clock reads for every particle.
 */
struct PSODiagnostics {
    double total_s {0.0};  //Whole run, from the call to the return.
    double setup_s {0.0};  //Validation, allocation and swarm initialization.
    //Wall time in the particle loop(s). C++ objective: update + objective. Batch objective: update
    //only.
    double swarm_s {0.0};
    //Batch objective only: wall time of the batch calls (including copying data in and out).
    double evaluate_s {0.0};
    //Batch objective: time inside the objective itself. C++ objective (diagnostics only): summed
    //over all threads.
    double objective_s {0.0};
    //Diagnostics only, C++ objective: particle update time summed over all threads. Batch
    //objective: equals swarm_s.
    double update_s {0.0};
    //Personal and global best bookkeeping outside the particle loop.
    double best_s {0.0};
    double output_s {0.0};      //Writing files and printing to the console.
    long long evaluations {0};  //Number of objective evaluations.
    int threads {1};            //Threads used for the particle loop.
    bool batch {false};         //True if the run used a batch objective.
    //True if objective_s/update_s hold per-call thread times (C++ objective with diagnostics on).
    bool thread_times {false};

    PSODiagnostics() = default;

    //Timings of a run with this many threads and this objective type. Per-call thread times are
    //measured for a C++ objective with diagnostics on.
    PSODiagnostics(int threads_, bool batch_, bool diagnostics)
        : threads(threads_),
          batch(batch_),
          thread_times(!batch_ && diagnostics){
    }

    //Zero every time and the evaluation count, keeping threads, batch and thread_times (for a
    //diagnostics window).
    void reset_times(){
        *this = PSODiagnostics(threads, batch, thread_times);
    }
};


namespace pso_detail {

using Clock = std::chrono::steady_clock;

inline double seconds_between(Clock::time_point start, Clock::time_point end){
    return std::chrono::duration<double>(end - start).count();
}

/**
 * @brief Time spent in each section of one iteration, added to a PSODiagnostics with add_iteration.
 */
struct IterationTimes {
    double swarm_s {0.0};
    double evaluate_s {0.0};
    double objective_s {0.0};
    double update_s {0.0};
    double best_s {0.0};
    double output_s {0.0};
};

//Add one iteration's times and its evaluations (one per particle) to a running total.
void add_iteration(
    PSODiagnostics& total,
    const IterationTimes& times,
    size_t nparticles
);


//CONSOLE OUTPUT. Every function leaves std::cout's number formatting as it found it.

//Banner with every setting, printed before the first iteration.
void print_start_banner(
    const PSOSettings& settings,
    size_t ndims,
    int threads,
    bool batch,
    const std::filesystem::path& output_folder
);

//Progress line of one iteration (verbose).
void print_iteration_line(
    int iteration,
    double gbest_val,
    double elapsed_ms
);

//Diagnostics line of the iterations first_iteration ... last_iteration, whose times are in window.
void print_diagnostics_window(
    const PSODiagnostics& window,
    int first_iteration,
    int last_iteration,
    double gbest_val
);

//Where a file was saved.
void print_saved_file(const std::string& what, const std::filesystem::path& file);

//Summary after the last iteration: best value and position, evaluations, total time.
void print_end_summary(
    double best_val,
    const std::vector<double>& best_pos,
    long long evaluations,
    double total_s
);

//Final table of where the time went (diagnostics).
void print_diagnostics_table(const PSODiagnostics& stats, int iterations);


//OUTPUT FILES. Every function creates the folder if needed and throws std::runtime_error if a file
//cannot be opened.

inline constexpr const char* HISTORY_FILENAME {"history.csv"};
inline constexpr const char* DOMAIN_FILENAME {"domain.csv"};
inline constexpr const char* LOSS_FILENAME {"loss.csv"};

//Open history.csv and write its header: iteration, particle, x0 ... x{ndims-1}, f.
std::ofstream open_history_file(const std::filesystem::path& folder, size_t ndims);

//Append one iteration to history.csv: one row per particle, physical coordinates (row-major
//nparticles x ndims) and values.
void append_history(
    std::ofstream& file,
    int iteration,
    const std::vector<double>& xphys,
    const std::vector<double>& fvals,
    size_t ndims
);

//Write domain.csv: one row per dimension, dim, lo, hi.
void write_domain_csv(
    const std::filesystem::path& folder,
    const std::vector<double>& lo,
    const std::vector<double>& hi
);

//Write loss.csv (iteration, f: the global best after every iteration) and return its path.
std::filesystem::path write_loss_csv(
    const std::filesystem::path& folder,
    const std::vector<double>& loss_history
);

} //namespace pso_detail
