/**
 * @file pso_diagnostics.hpp
 * @author Lavya D. Ghanwat (Pizzaman2629)
 * @brief Timings, console output and output files of a PSO run.
 *
 *  - PSODiagnostics: time spent in each part of a run, returned in PSOResult.
 *  - Console output: start banner, progress lines, diagnostics lines, end summary and the final
 *    diagnostics table.
 *  - Output files in <run_dir>/<optimizer_dir>/: history.csv, domain.csv and loss.csv.
 *
 * None of these functions affect the results of a run.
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
 * @brief Time spent in each part of a run, in seconds.
 *
 * Wall times are always measured. Times per thread are only measured with PSOSettings::diagnostics,
 * because they read the clock several times for every particle. Some fields depend on the kind of
 * objective: "C++" evaluates one point (run_pso), "batch" the whole swarm (run_pso_batch).
 */
struct PSODiagnostics {
    double total_s {0.0};  //Whole run.
    double setup_s {0.0};  //Input checks, memory allocation and initialization.
    //Loop over the particles. C++: move and evaluate. Batch: only move.
    double swarm_s {0.0};
    //Batch only: calls of the objective, including the conversion of the data.
    double evaluate_s {0.0};
    //Evaluation itself. C++: summed over all threads, only with diagnostics. Batch: as reported by
    //the objective.
    double objective_s {0.0};
    //Moving the particles. C++: summed over all threads, only with diagnostics. Batch: equal to
    //swarm_s.
    double update_s {0.0};
    double best_s {0.0};        //Updating the bests and inertia weights after the particle loop.
    double output_s {0.0};      //Writing files and printing to the console.
    long long evaluations {0};  //Number of objective evaluations.
    int threads {1};            //Number of threads of the particle loop.
    bool batch {false};         //Whether the run used a batch objective.
    bool thread_times {false};  //Whether objective_s and update_s are sums over all threads.

    PSODiagnostics() = default;

    /**
     * @brief Create timings that are all zero.
     *
     * @param threads_ Number of threads of the particle loop.
     * @param batch_ Whether the run uses a batch objective.
     * @param diagnostics Whether PSOSettings::diagnostics is on.
     */
    PSODiagnostics(int threads_, bool batch_, bool diagnostics)
        : threads(threads_),
          batch(batch_),
          thread_times(!batch_ && diagnostics){
    }

    /**
     * @brief Reset all times and the number of evaluations. The description of the run (threads,
     * batch, thread_times) is kept.
     */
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
 * @brief Time spent in each part of one iteration. See PSODiagnostics for the fields.
 */
struct IterationTimes {
    double swarm_s {0.0};
    double evaluate_s {0.0};
    double objective_s {0.0};
    double update_s {0.0};
    double best_s {0.0};
    double output_s {0.0};
};

//Add the times and the number of evaluations of one iteration to total.
void add_iteration(
    PSODiagnostics& total,
    const IterationTimes& times,
    size_t evaluations
);


//CONSOLE OUTPUT. The number format of std::cout is restored after every function.

//Banner with the settings, printed before the first iteration.
void print_start_banner(
    const PSOSettings& settings,
    size_t ndims,
    int threads,
    bool batch,
    const std::filesystem::path& output_folder
);

//Progress line of one iteration, for PSOSettings::verbose.
void print_iteration_line(
    int iteration,
    double gbest_val,
    double elapsed_ms
);

//Diagnostics line for the iterations first_iteration ... last_iteration, with their times in
//window.
void print_diagnostics_window(
    const PSODiagnostics& window,
    int first_iteration,
    int last_iteration,
    double gbest_val
);

//Line with the path of a saved file.
void print_saved_file(const std::string& what, const std::filesystem::path& file);

//Summary after the last iteration: best value and position, evaluations, total time.
void print_end_summary(
    double best_val,
    const std::vector<double>& best_pos,
    long long evaluations,
    double total_s
);

//Final table with the time spent in each part, for PSOSettings::diagnostics.
void print_diagnostics_table(const PSODiagnostics& stats, int iterations);


//OUTPUT FILES. The folder is created if needed. All functions throw std::runtime_error if a file
//cannot be opened.

inline constexpr const char* HISTORY_FILENAME {"history.csv"};
inline constexpr const char* DOMAIN_FILENAME {"domain.csv"};
inline constexpr const char* LOSS_FILENAME {"loss.csv"};

//Create history.csv and write its header: iteration, particle, x0 ... x{ndims-1}, f.
std::ofstream open_history_file(const std::filesystem::path& folder, size_t ndims);

//Append one turn to history.csv, one row per particle. first_particle is the number of its first
//particle, counted over all swarms. points holds the evaluated points in physical coordinates
//(row-major, particles of the turn x ndims) and fvals their objective values.
void append_history(
    std::ofstream& file,
    int iteration,
    size_t first_particle,
    const std::vector<double>& points,
    const std::vector<double>& fvals,
    size_t ndims
);

//Write the bounds to domain.csv, one row per dimension: dim, lo, hi.
void write_domain_csv(
    const std::filesystem::path& folder,
    const std::vector<double>& lo,
    const std::vector<double>& hi
);

//Write the global best value after every iteration to loss.csv (iteration, f). Returns its path.
std::filesystem::path write_loss_csv(
    const std::filesystem::path& folder,
    const std::vector<double>& loss_history
);

} //namespace pso_detail
