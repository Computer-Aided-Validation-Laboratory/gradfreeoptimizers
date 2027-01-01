/**
 * @file pso_diagnostics.cpp
 * @author Lavya D. Ghanwat (Pizzaman2629)
 * @brief Timings, console output and output files of a PSO run (implementation).
 *
 * @version 0.1
 * @date 2026-12-10
 *
 * @copyright Copyright (c) 2026
 *
 */

#include "pso_diagnostics.hpp"

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

#include "pso.hpp"

namespace {

//Console line separator, same width as the rest of the project's banners.
const std::string& separator(){
    static const std::string line(99, '-');
    return line;
}

double percent(double part, double whole){
    return whole > 0.0 ? 100.0 * part / whole : 0.0;
}

//Format a position as [a, b, c], cutting long vectors short.
std::string format_position(const std::vector<double>& x, size_t max_entries = 10){
    std::ostringstream out;
    out << std::setprecision(6) << "[";
    const size_t shown {std::min(x.size(), max_entries)};
    for(size_t k = 0; k < shown; k++){
        out << (k ? ", " : "") << x[k];
    }
    if(x.size() > shown){
        out << ", ... (" << x.size() - shown << " more)";
    }
    out << "]";
    return out.str();
}

//Saves std::cout's number formatting and puts it back when it goes out of scope.
struct CoutStateGuard {
    std::ios_base::fmtflags flags {std::cout.flags()};
    std::streamsize precision {std::cout.precision()};
    ~CoutStateGuard(){
        std::cout.flags(flags);
        std::cout.precision(precision);
    }
};

//Open a file for writing with 12 significant digits, creating its folder first.
std::ofstream open_csv(const std::filesystem::path& file){
    std::filesystem::create_directories(file.parent_path());
    std::ofstream out(file);
    if(!out){
        throw std::runtime_error("Could not open " + file.string());
    }
    out << std::setprecision(12);
    return out;
}

} //namespace


namespace pso_detail {

void add_iteration(
    PSODiagnostics& total,
    const IterationTimes& times,
    size_t evaluations
){
    total.swarm_s += times.swarm_s;
    total.evaluate_s += times.evaluate_s;
    total.objective_s += times.objective_s;
    total.update_s += times.update_s;
    total.best_s += times.best_s;
    total.output_s += times.output_s;
    total.evaluations += static_cast<long long>(evaluations);
}


void print_start_banner(
    const PSOSettings& settings,
    size_t ndims,
    int threads,
    bool batch,
    const std::filesystem::path& output_folder
){
    const auto& line {separator()};
    std::cout << line << "\n" << "PARTICLE SWARM OPTIMIZATION" << "\n" << line << "\n";
    std::cout << " | Particles = " << settings.particles << " | Dimensions = " << ndims
              << " | Iterations = " << settings.iterations << " | Threads = " << threads
              << " | Objective = " << (batch ? "batch (one call per iteration)" : "C++") << " |\n";
    const MultiSwarmParameters multi_swarm {resolve_multi_swarm(settings.multi_swarm, ndims)};
    const size_t nswarms {split_dimensions(multi_swarm, ndims, settings.particles).size()};
    if(nswarms > 1){
        std::cout << " | Multi-swarm = " << describe_multi_swarm(settings.multi_swarm)
                  << " | Swarms = " << nswarms << " with " << settings.particles
                  << " particles each, taking turns in every iteration |\n";
    }
    std::cout << " | Learning = " << describe_learning(settings.learning)
              << " | Inertia = " << describe_inertia(settings.inertia)
              << " | Acceleration 1 = " << settings.acceleration1
              << " | Acceleration 2 = " << settings.acceleration2
              << " | Max velocity rate = " << settings.max_velocity_rate
              << " | Initial velocity rate = " << settings.initial_velocity_rate
              << " | Seed = " << settings.seed << " |\n";
    std::cout << " | Diagnostics = " << (settings.diagnostics ? "on" : "off");
    if(settings.save_loss || settings.save_history){
        std::cout << " | Output folder = " << output_folder.string();
    }
    if(settings.save_history){
        std::cout << " | history.csv: "
                  << nswarms * settings.particles * static_cast<size_t>(settings.iterations)
                  << " rows of "
                  << ndims + 3 << " values";
    }
    std::cout << " |\n" << line << std::endl;
}


void print_iteration_line(
    int iteration,
    double gbest_val,
    double elapsed_ms
){
    std::cout << " | Iteration = " << iteration << " | Global Best Value = " << gbest_val
              << " | Time = " << elapsed_ms << " ms |" << std::endl;
}


void print_diagnostics_window(
    const PSODiagnostics& window,
    int first_iteration,
    int last_iteration,
    double gbest_val
){
    const CoutStateGuard cout_state;
    const double window_s {window.swarm_s + window.evaluate_s + window.best_s + window.output_s};
    const double per_eval_us {
        window.evaluations > 0 ? 1e6 * window.objective_s / static_cast<double>(window.evaluations)
                               : 0.0
    };
    std::cout << std::fixed << std::setprecision(2) << " | [diag] Iterations " << first_iteration
              << "-" << last_iteration << " | Loop = " << 1000.0 * window_s << " ms";
    if(window.batch){
        std::cout << " | Update = " << 1000.0 * window.swarm_s << " ms ("
                  << percent(window.swarm_s, window_s) << "%)"
                  << " | Objective call = " << 1000.0 * window.evaluate_s << " ms ("
                  << percent(window.evaluate_s, window_s) << "%)";
    }
    else{
        const double thread_total {window.update_s + window.objective_s};
        std::cout << " | Particle loop = " << 1000.0 * window.swarm_s << " ms ("
                  << percent(window.swarm_s, window_s) << "%)"
                  << " | Thread time: objective " << percent(window.objective_s, thread_total)
                  << "% / update " << percent(window.update_s, thread_total) << "%";
    }
    std::cout << " | Per evaluation = " << per_eval_us << " us"
              << " | Best = " << std::scientific << std::setprecision(4) << gbest_val << " |"
              << std::endl;
}


void print_saved_file(const std::string& what, const std::filesystem::path& file){
    std::cout << " | Saved " << what << " to: " << file.string() << std::endl;
}


void print_end_summary(
    double best_val,
    const std::vector<double>& best_pos,
    long long evaluations,
    double total_s
){
    const CoutStateGuard cout_state;
    std::cout << separator() << "\n";
    std::cout << " | PSO finished | Best value = " << std::setprecision(10) << best_val
              << " | Evaluations = " << evaluations << " | Total time = " << std::setprecision(4)
              << total_s << " s |\n";
    std::cout << " | Best position = " << format_position(best_pos) << "\n";
}


void print_diagnostics_table(const PSODiagnostics& stats, int iterations){
    const CoutStateGuard cout_state;
    const auto& line {separator()};
    const double total {stats.total_s};
    const double accounted {
        stats.setup_s + stats.swarm_s + stats.evaluate_s + stats.best_s + stats.output_s
    };
    const double evals {static_cast<double>(std::max<long long>(stats.evaluations, 1))};
    auto row = [&](const std::string& name, double seconds){
        std::cout << " | " << std::left << std::setw(34) << name << std::right << std::fixed
                  << std::setprecision(4) << std::setw(12) << seconds << " s" << std::setw(10)
                  << std::setprecision(2) << percent(seconds, total) << " % |\n";
    };

    std::cout << line << "\n" << "PSO DIAGNOSTICS (wall time)" << "\n" << line << "\n";
    row("Setup (validation, initialization)", stats.setup_s);
    if(stats.batch){
        row("Particle update (parallel)", stats.swarm_s);
        row("Objective batch calls", stats.evaluate_s);
        row("  of which inside the objective", stats.objective_s);
        row("  of which data transfer/overhead",
            std::max(0.0, stats.evaluate_s - stats.objective_s));
    }
    else{
        row("Particle loop (update + objective)", stats.swarm_s);
    }
    row("Best bookkeeping", stats.best_s);
    row("Output (files, console)", stats.output_s);
    row("Unaccounted", std::max(0.0, total - accounted));
    row("Total", total);
    std::cout << line << "\n";

    std::cout << std::setprecision(3);
    if(!stats.batch){
        const double thread_total {stats.update_s + stats.objective_s};
        std::cout << " | Thread time (summed over " << stats.threads
                  << " threads): objective = " << stats.objective_s << " s ("
                  << percent(stats.objective_s, thread_total) << "%) | update = " << stats.update_s
                  << " s (" << percent(stats.update_s, thread_total) << "%) |\n";
        std::cout << " | Parallel efficiency of the particle loop = "
                  << percent(thread_total, stats.swarm_s * stats.threads)
                  << "% (thread time / (loop wall time x threads)) |\n";
    }
    std::cout << " | Mean objective time per evaluation = " << 1e6 * stats.objective_s / evals
              << " us"
              << " | Mean iteration time = "
              << (iterations > 0 ? 1000.0 * (total - stats.setup_s) / iterations : 0.0) << " ms"
              << " | Evaluations per second = " << std::setprecision(0)
              << (total > 0.0 ? stats.evaluations / total : 0.0) << " |\n";
    std::cout << line << std::endl;
}


std::ofstream open_history_file(const std::filesystem::path& folder, size_t ndims){
    std::ofstream file {open_csv(folder / HISTORY_FILENAME)};
    file << "iteration,particle";
    for(size_t d = 0; d < ndims; ++d){
        file << ",x" << d;
    }
    file << ",f\n";
    return file;
}


void append_history(
    std::ofstream& file,
    int iteration,
    size_t first_particle,
    const std::vector<double>& points,
    const std::vector<double>& fvals,
    size_t ndims
){
    for(size_t particle_idx = 0; particle_idx < fvals.size(); ++particle_idx){
        file << iteration << "," << first_particle + particle_idx;
        for(size_t d = 0; d < ndims; ++d){
            file << "," << points[particle_idx * ndims + d];
        }
        file << "," << fvals[particle_idx] << "\n";
    }
}


void write_domain_csv(
    const std::filesystem::path& folder,
    const std::vector<double>& lo,
    const std::vector<double>& hi
){
    std::ofstream file {open_csv(folder / DOMAIN_FILENAME)};
    file << "dim,lo,hi\n";
    for(size_t d = 0; d < lo.size(); ++d){
        file << d << "," << lo[d] << "," << hi[d] << "\n";
    }
}


std::filesystem::path write_loss_csv(
    const std::filesystem::path& folder,
    const std::vector<double>& loss_history
){
    const std::filesystem::path path {folder / LOSS_FILENAME};
    std::ofstream file {open_csv(path)};
    file << "iteration,f\n";
    for(size_t k = 0; k < loss_history.size(); k++){
        file << k << "," << loss_history[k] << "\n";
    }
    return path;
}

} //namespace pso_detail
