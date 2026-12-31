/**
 * @file learning.cpp
 * @author Lavya D. Ghanwat (Pizzaman2629)
 * @brief Learning methods (implementation): properties and parameters of the methods, and the
 * choice of exemplars for CLPSO.
 *
 * @version 0.1
 * @date 2026-12-25
 *
 * @copyright Copyright (c) 2026
 *
 */

#include "learning.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string_view>

#include "../pso_workers_constants.hpp"
#include "../wyrand.hpp"

using pso_workers::round_to_cache_line;

namespace {

//Default of a limit that is only applied if the user sets it.
constexpr double NO_LIMIT {std::numeric_limits<double>::infinity()};

//Properties of all methods, see LearningMethodInfo. Must be in the order of LearningMethod, because
//the enum value is used as the index.
const std::vector<LearningMethodInfo> METHODS {
    {.method = LearningMethod::Standard,
     .name = "standard",
     .parameters = {},
     .min_particles = 1,
     .has_social_pull = true,
     .uses_exemplars = false,
     .reads_other_bests = false,
     .uses_intervals = false,
     .uses_trials = false},
    {.method = LearningMethod::Comprehensive,
     .name = "comprehensive",
     .parameters = {{"refreshing_gap", 7.0}, {"pc_min", 0.05}, {"pc_max", 0.5}},
     .min_particles = 3,
     .has_social_pull = false,
     .uses_exemplars = true,
     .reads_other_bests = true,
     .uses_intervals = false,
     .uses_trials = false},
    {.method = LearningMethod::EnhancedComprehensive,
     .name = "enhanced_comprehensive",
     .parameters =
         {{"refreshing_gap", 7.0},
          {"pc_min", 0.05},
          {"pc_max", 0.5, ParameterUse::WithFixedProbabilities},
          {"perturbation", 1.0, ParameterUse::Always, true},
          {"perturbation_inertia", 0.5, ParameterUse::WithPerturbation},
          {"perturbation_std", 0.65, ParameterUse::WithPerturbation},
          {"ranked_probabilities", 1.0, ParameterUse::Always, true},
          {"pc_max_start", 0.3, ParameterUse::WithRankedProbabilities},
          {"pc_max_end", 0.75, ParameterUse::WithRankedProbabilities},
          {"exploit_ratio", 0.002},
          {"exploit_bound", NO_LIMIT}},
     .min_particles = 3,
     .has_social_pull = false,
     .uses_exemplars = true,
     .reads_other_bests = true,
     .uses_intervals = true,
     .uses_trials = false},
    {.method = LearningMethod::Dimensional,
     .name = "dimensional",
     .parameters = {{"share_trials", 1.0, ParameterUse::Always, true}},
     .min_particles = 1,
     .has_social_pull = true,
     .uses_exemplars = false,
     .reads_other_bests = false,
     .uses_intervals = false,
     .uses_trials = true},
};

//Connects the name of a parameter with its members in LearningSettings (given by the user) and
//LearningParameters (resolved), so that all parameters can be handled in one loop.
struct ParameterField {
    std::string_view name;
    std::optional<double> LearningSettings::* given;
    double LearningParameters::* resolved;
};
constexpr ParameterField FIELDS[] {
    {"refreshing_gap", &LearningSettings::refreshing_gap, &LearningParameters::refreshing_gap},
    {"pc_min", &LearningSettings::pc_min, &LearningParameters::pc_min},
    {"pc_max", &LearningSettings::pc_max, &LearningParameters::pc_max},
    {"perturbation", &LearningSettings::perturbation, &LearningParameters::perturbation},
    {"perturbation_inertia",
     &LearningSettings::perturbation_inertia,
     &LearningParameters::perturbation_inertia},
    {"perturbation_std",
     &LearningSettings::perturbation_std,
     &LearningParameters::perturbation_std},
    {"ranked_probabilities",
     &LearningSettings::ranked_probabilities,
     &LearningParameters::ranked_probabilities},
    {"pc_max_start", &LearningSettings::pc_max_start, &LearningParameters::pc_max_start},
    {"pc_max_end", &LearningSettings::pc_max_end, &LearningParameters::pc_max_end},
    {"exploit_ratio", &LearningSettings::exploit_ratio, &LearningParameters::exploit_ratio},
    {"exploit_bound", &LearningSettings::exploit_bound, &LearningParameters::exploit_bound},
    {"share_trials", &LearningSettings::share_trials, &LearningParameters::share_trials},
};

/**
 * @brief Whether a part of EnhancedComprehensive is on. Switches that the user has not set are on.
 */
bool is_on(const std::optional<double>& given){
    return given.value_or(1.0) != 0.0;
}

/**
 * @brief Whether a parameter has an effect with the switches of these settings.
 */
bool is_used(ParameterUse use, const LearningSettings& settings){
    switch(use){
        case ParameterUse::Always:
            return true;
        case ParameterUse::WithPerturbation:
            return is_on(settings.perturbation);
        case ParameterUse::WithRankedProbabilities:
            return is_on(settings.ranked_probabilities);
        case ParameterUse::WithFixedProbabilities:
            return !is_on(settings.ranked_probabilities);
    }
    return true;
}

/**
 * @brief The settings that the run really uses: those of Comprehensive if both parts of
 * EnhancedComprehensive are off, otherwise the same.
 */
LearningSettings reduce_settings(const LearningSettings& settings){
    LearningSettings reduced {settings};
    if(is_reduced_to_comprehensive(settings)){
        reduced.method = LearningMethod::Comprehensive;
        reduced.perturbation.reset();
        reduced.ranked_probabilities.reset();
    }
    return reduced;
}

/**
 * @brief Curve of the learning probabilities, from 0 for the first place to 1 for the last.
 *
 * (exp(10 place / (n - 1)) - 1) / (exp(10) - 1), with place = 0 for the first particle. The papers
 * count from 1 and have place - 1 instead. The curve rises slowly at first, so most particles rely
 * on their own best and only the last ones learn much from others. n - 1 is never 0:
 * validate_and_build_bounds rejects swarms smaller than min_particles.
 */
double calc_rise(size_t place, size_t nparticles){
    const double last {static_cast<double>(nparticles - 1)};
    return (std::exp(10.0 * static_cast<double>(place) / last) - 1.0) / (std::exp(10.0) - 1.0);
}

//Number of particles from which on the swarm is sorted to get the ranks. In smaller swarms it is
//faster to count the better particles, only for those that need their rank.
constexpr size_t MIN_PARTICLES_TO_SORT {2000};

/**
 * @brief Whether the ranks of the personal bests come from sorting the swarm.
 */
bool sorts_personal_bests(const LearningParameters& parameters, size_t nparticles){
    return parameters.ranked_probabilities != 0.0 && nparticles >= MIN_PARTICLES_TO_SORT;
}

/**
 * @brief Number of doubles that take up as much memory as count 4-byte integers.
 */
constexpr size_t count_doubles(size_t count){
    return (count + 1) / 2;
}


//RANDOM NUMBERS. All parts of a run share one random stream, each starting at its own position:
//      0            swarm and velocity updates (pso_detail::first_draw)
//      2^63         inertia weights (inertia.cpp)
//      2^63 + 2^62  learning method
//Here every (iteration, particle) pair has 3 * ndims + 2 consecutive numbers:
//      3 * d        whether to learn from another particle in dimension d
//      3 * d + 1    first candidate for dimension d
//      3 * d + 2    second candidate for dimension d
//      3 * ndims    dimension used if no dimension learns from another particle ...
//      3 * ndims + 1    ... and the particle to learn from in it
//Positions wrap around at 2^64. Extremely long runs therefore use some numbers twice, but stay
//reproducible.
constexpr std::uint64_t FIRST_LEARNING_DRAW {(std::uint64_t{1} << 63) + (std::uint64_t{1} << 62)};

/**
 * @brief Convert a uniform random number on [0, 1) to an index from 0 to count - 1.
 */
size_t scale_to_index(double uniform, size_t count){
    return static_cast<size_t>(uniform * static_cast<double>(count));
}

/**
 * @brief Choose a random particle other than particle_idx, all with the same probability.
 *
 * Draws a place in the list of the other nparticles - 1 particles. Places from particle_idx on
 * belong to the particle one index higher, because particle_idx is missing from the list.
 *
 * @param uniform Random number on [0, 1).
 */
size_t pick_other(
    double uniform,
    size_t nparticles,
    size_t particle_idx
){
    size_t place {scale_to_index(uniform, nparticles - 1)};
    if(place >= particle_idx){
        ++place;
    }
    return place;
}

/**
 * @brief Choose a random particle other than particle_idx and rival, all with the same probability.
 *
 * Works like pick_other, with two particles missing from the list. The lower index must be skipped
 * first.
 */
size_t pick_third(
    double uniform,
    size_t nparticles,
    size_t particle_idx,
    size_t rival
){
    size_t place {scale_to_index(uniform, nparticles - 2)};
    if(place >= std::min(particle_idx, rival)){
        ++place;
    }
    if(place >= std::max(particle_idx, rival)){
        ++place;
    }
    return place;
}

} //namespace


const std::vector<LearningMethodInfo>& get_learning_methods(){
    return METHODS;
}

const LearningMethodInfo& get_learning_info(LearningMethod method){
    return METHODS.at(static_cast<size_t>(method));
}


LearningMethod find_learning_method(const std::string& name){
    std::string names;
    for(const auto& info : METHODS){
        if(info.name == name){
            return info.method;
        }
        names += (names.empty() ? "" : ", ") + info.name;
    }
    throw std::invalid_argument(
        "Unknown learning method '" + name + "'. The methods are: " + names
    );
}


bool is_reduced_to_comprehensive(const LearningSettings& settings){
    return settings.method == LearningMethod::EnhancedComprehensive
        && !is_on(settings.perturbation) && !is_on(settings.ranked_probabilities);
}


LearningParameters resolve_learning(const LearningSettings& user_settings){
    const LearningSettings settings {reduce_settings(user_settings)};
    const LearningMethodInfo& info {get_learning_info(settings.method)};

    LearningParameters parameters;
    parameters.method = settings.method;
    for(const auto& field : FIELDS){
        const std::optional<double>& given {settings.*field.given};
        const auto parameter {
            std::find_if(info.parameters.begin(), info.parameters.end(), [&](const auto& p){
                return p.name == field.name;
            })
        };
        if(parameter == info.parameters.end()){
            if(!given){
                continue;
            }
            throw std::invalid_argument(
                "Learning method '" + info.name + "' does not use " + std::string(field.name) + "!"
            );
        }
        if(!is_used(parameter->use, settings)){
            if(!given){
                continue;
            }
            throw std::invalid_argument(
                "Learning: " + parameter->name + " has no effect with perturbation="
                + (is_on(settings.perturbation) ? "on" : "off") + " and ranked_probabilities="
                + (is_on(settings.ranked_probabilities) ? "on" : "off") + "!"
            );
        }
        if(given && !std::isfinite(*given)){
            throw std::invalid_argument(
                "Learning: " + parameter->name + " must be a finite number!"
            );
        }
        const double value {given.value_or(parameter->default_value)};
        if(parameter->is_switch && value != 0.0 && value != 1.0){
            throw std::invalid_argument(
                "Learning: " + parameter->name + " must be true or false!"
            );
        }
        parameters.*field.resolved = value;
    }

    //Parameters that the method does not use are 0 and pass these checks. The upper limit keeps the
    //gap within the range of the 4-byte counter.
    if(parameters.refreshing_gap < 0.0
       || parameters.refreshing_gap != std::floor(parameters.refreshing_gap)
       || parameters.refreshing_gap > 1e9){
        throw std::invalid_argument(
            "Learning: refreshing_gap must be a whole number from 0 to 1e9!"
        );
    }
    if(parameters.ranked_probabilities != 0.0){
        if(!(parameters.pc_min >= 0.0 && parameters.pc_min <= parameters.pc_max_start
             && parameters.pc_max_start <= parameters.pc_max_end
             && parameters.pc_max_end <= 1.0)){
            throw std::invalid_argument(
                "Learning: the probabilities must be 0 <= pc_min <= pc_max_start <= pc_max_end "
                "<= 1!"
            );
        }
    }
    else if(!(parameters.pc_min >= 0.0 && parameters.pc_min <= parameters.pc_max
              && parameters.pc_max <= 1.0)){
        throw std::invalid_argument(
            "Learning: pc_min and pc_max must be probabilities with 0 <= pc_min <= pc_max <= 1!"
        );
    }
    if(parameters.perturbation_inertia < 0.0 || parameters.perturbation_std < 0.0
       || parameters.exploit_bound < 0.0){
        throw std::invalid_argument(
            "Learning: perturbation_inertia, perturbation_std and exploit_bound must not be "
            "negative!"
        );
    }
    if(!(parameters.exploit_ratio >= 0.0 && parameters.exploit_ratio <= 1.0)){
        throw std::invalid_argument("Learning: exploit_ratio must be from 0 to 1!");
    }
    return parameters;
}


std::string describe_learning(const LearningSettings& user_settings){
    const LearningSettings settings {reduce_settings(user_settings)};
    const LearningMethodInfo& info {get_learning_info(settings.method)};
    std::ostringstream out;
    out << info.name;
    std::string separator {"("};
    for(const auto& parameter : info.parameters){
        if(!is_used(parameter.use, settings)){
            continue;
        }
        const auto* field {std::find_if(std::begin(FIELDS), std::end(FIELDS), [&](const auto& f){
            return f.name == parameter.name;
        })};
        const double value {(settings.*field->given).value_or(parameter.default_value)};
        out << separator << parameter.name << "=";
        if(parameter.is_switch){
            out << (value != 0.0 ? "on" : "off");
        }
        else if(value == NO_LIMIT){
            out << "off";
        }
        else{
            out << value;
        }
        separator = ", ";
    }
    if(!info.parameters.empty()){
        out << ")";
    }
    return out.str();
}


size_t LearningState::memory_size(
    const LearningParameters& parameters,
    size_t nparticles,
    size_t ndims
){
    const LearningMethodInfo& info {get_learning_info(parameters.method)};
    size_t doubles {0};
    if(info.uses_exemplars){
        if(parameters.ranked_probabilities == 0.0){
            doubles += round_to_cache_line(nparticles);  //learning_probability
        }
        doubles += round_to_cache_line(count_doubles(nparticles));          //stuck_iterations
        doubles += round_to_cache_line(count_doubles(nparticles * ndims));  //exemplars
    }
    if(info.uses_intervals){
        doubles += round_to_cache_line(ndims);                 //interval_center
        doubles += round_to_cache_line(count_doubles(ndims));  //is_exploited
        doubles += round_to_cache_line(count_doubles(ndims));  //was_exploited
        doubles += round_to_cache_line(1);                     //current_pc_max
    }
    if(sorts_personal_bests(parameters, nparticles)){
        doubles += 2 * round_to_cache_line(count_doubles(nparticles));  //ranking and rank
    }
    if(info.uses_trials){
        doubles += round_to_cache_line(count_doubles(nparticles));  //stuck_iterations
        doubles += round_to_cache_line(nparticles * ndims);         //exemplar_pos
        doubles += round_to_cache_line(nparticles);                 //exemplar_val
        doubles += round_to_cache_line(ndims);                      //best_trial_pos
        doubles += round_to_cache_line(1);                          //best_trial_val
    }
    return doubles;
}


LearningState::LearningState(
    const LearningParameters& parameters_,
    size_t nparticles_,
    size_t ndims_,
    double* shared_memory
)
    : parameters(parameters_),
      nparticles(nparticles_),
      ndims(ndims_),
      reads_other_bests(get_learning_info(parameters_.method).reads_other_bests),
      uses_intervals(get_learning_info(parameters_.method).uses_intervals),
      uses_trials(get_learning_info(parameters_.method).uses_trials),
      owned_memory(shared_memory ? 0 : memory_size(parameters_, nparticles_, ndims_)){

    //Place the arrays one after another in the block, in the same order as in memory_size.
    double* memory {shared_memory ? shared_memory : owned_memory.data()};
    auto take_doubles = [&](size_t count){
        const std::span<double> values {memory, count};
        memory += round_to_cache_line(count);
        return values;
    };
    auto take_integers = [&](size_t count){
        const std::span<std::uint32_t> values {reinterpret_cast<std::uint32_t*>(memory), count};
        memory += round_to_cache_line(count_doubles(count));
        return values;
    };

    if(get_learning_info(parameters.method).uses_exemplars){
        if(parameters.ranked_probabilities == 0.0){
            learning_probability = take_doubles(nparticles);
        }
        stuck_iterations = take_integers(nparticles);
        exemplars = take_integers(nparticles * ndims);
    }
    if(uses_intervals){
        interval_center = take_doubles(ndims);
        is_exploited = take_integers(ndims);
        was_exploited = take_integers(ndims);
        current_pc_max = take_doubles(1);
    }
    if(sorts_personal_bests(parameters, nparticles)){
        ranking = take_integers(nparticles);
        rank = take_integers(nparticles);
    }
    if(uses_trials){
        stuck_iterations = take_integers(nparticles);
        exemplar_pos = take_doubles(nparticles * ndims);
        exemplar_val = take_doubles(nparticles);
        best_trial_pos = take_doubles(ndims);
        best_trial_val = take_doubles(1);
    }
}


void LearningState::initialize(){
    //Arrays that the method does not use are empty, so nothing happens for them.
    for(size_t particle_idx = 0; particle_idx < learning_probability.size(); ++particle_idx){
        learning_probability[particle_idx] = parameters.pc_min
            + (parameters.pc_max - parameters.pc_min) * calc_rise(particle_idx, nparticles);
    }

    //Every particle is its own exemplar until the first choice in iteration 1.
    std::fill(stuck_iterations.begin(), stuck_iterations.end(), 0u);
    for(size_t index = 0; index < exemplars.size(); ++index){
        exemplars[index] = static_cast<std::uint32_t>(index / ndims);
    }

    //No dimension is exploited before there are personal bests.
    std::fill(interval_center.begin(), interval_center.end(), 0.0);
    std::fill(is_exploited.begin(), is_exploited.end(), 0u);
    std::fill(was_exploited.begin(), was_exploited.end(), 0u);
    std::fill(current_pc_max.begin(), current_pc_max.end(), parameters.pc_max_start);

    //Without personal bests, the particles are ranked by their index.
    std::iota(ranking.begin(), ranking.end(), 0u);
    std::iota(rank.begin(), rank.end(), 0u);

    //Until a particle has a personal best, its exemplar equals the initial value of the personal
    //best (GBSwarmTopology::initialize).
    std::fill(exemplar_pos.begin(), exemplar_pos.end(), 0.0);
    std::fill(exemplar_val.begin(), exemplar_val.end(), std::numeric_limits<double>::infinity());
    std::fill(best_trial_pos.begin(), best_trial_pos.end(), 0.0);
    std::fill(
        best_trial_val.begin(),
        best_trial_val.end(),
        std::numeric_limits<double>::infinity()
    );
}


void LearningState::update_best_trial(){
    for(size_t particle_idx = 0; particle_idx < nparticles; ++particle_idx){
        if(exemplar_val[particle_idx] < best_trial_val[0]){
            best_trial_val[0] = exemplar_val[particle_idx];
            const double* exemplar {&exemplar_pos[particle_idx * ndims]};
            std::copy(exemplar, exemplar + ndims, best_trial_pos.begin());
        }
    }
}


double LearningState::get_learning_probability(
    size_t particle_idx,
    std::span<const double> pbest_val
) const {
    if(parameters.ranked_probabilities == 0.0){
        return learning_probability[particle_idx];
    }

    //The place of a particle is the number of particles with a better personal best. On equal
    //values the lower index is better, so all places are different.
    size_t place {0};
    if(!rank.empty()){
        place = rank[particle_idx];
    }
    else{
        //Only particles that choose new exemplars need their place, so counting is cheaper than
        //sorting the swarm, and it needs no serial phase.
        const double own_value {pbest_val[particle_idx]};
        for(size_t other = 0; other < particle_idx; ++other){
            place += pbest_val[other] <= own_value ? 1 : 0;
        }
        for(size_t other = particle_idx + 1; other < pbest_val.size(); ++other){
            place += pbest_val[other] < own_value ? 1 : 0;
        }
    }
    return parameters.pc_min
        + (current_pc_max[0] - parameters.pc_min) * calc_rise(place, nparticles);
}


void LearningState::sort_personal_bests(std::span<const double> pbest_val){
    std::sort(ranking.begin(), ranking.end(), [&](std::uint32_t a, std::uint32_t b){
        return pbest_val[a] < pbest_val[b] || (pbest_val[a] == pbest_val[b] && a < b);
    });
    for(size_t place = 0; place < ranking.size(); ++place){
        rank[ranking[place]] = static_cast<std::uint32_t>(place);
    }
}


void LearningState::update_exploitation(
    const BestIntervals& intervals,
    const double* search_lo,
    const double* search_hi
){
    size_t ever_exploited {0};
    for(size_t d = 0; d < ndims; ++d){
        const double width {intervals.hi[d] - intervals.lo[d]};
        const double physical_width {width * (search_hi[d] - search_lo[d])};
        const bool exploited {
            width <= parameters.exploit_ratio && physical_width <= parameters.exploit_bound
        };
        is_exploited[d] = exploited ? 1u : 0u;
        was_exploited[d] |= is_exploited[d];
        ever_exploited += was_exploited[d];
        interval_center[d] = (intervals.lo[d] + intervals.hi[d]) / 2.0;
    }

    //The logarithm to the base ndims + 1 rises from 0 (no dimension) to 1 (all dimensions).
    const double progress {
        std::log(static_cast<double>(ever_exploited + 1)) / std::log(static_cast<double>(ndims + 1))
    };
    current_pc_max[0] = parameters.pc_max_start
        + (parameters.pc_max_end - parameters.pc_max_start) * progress;
}


void LearningState::choose_exemplars(
    size_t particle_idx,
    int iteration,
    std::span<const double> pbest_val,
    std::uint64_t stream_start
){

    //draw(k) is random number k of this particle in this iteration, see FIRST_LEARNING_DRAW.
    const std::uint64_t numbers_per_cell {3 * static_cast<std::uint64_t>(ndims) + 2};
    const std::uint64_t cell {
        wyrand::calc_cell(static_cast<std::uint64_t>(iteration), particle_idx)
    };
    const std::uint64_t first {FIRST_LEARNING_DRAW + numbers_per_cell * cell};
    auto draw = [&](std::uint64_t place){
        return wyrand::draw_unit(stream_start, first + place);
    };

    const std::span<std::uint32_t> own_exemplars {exemplars.subspan(particle_idx * ndims, ndims)};
    const double probability {get_learning_probability(particle_idx, pbest_val)};
    bool learns_from_others {false};

    for(size_t d = 0; d < ndims; ++d){
        size_t exemplar {particle_idx};
        if(draw(3 * d) < probability){
            //Tournament: of two random other particles, take the one with the better personal best.
            //On a tie the second one wins.
            const double uniform1 {draw(3 * d + 1)};
            const double uniform2 {draw(3 * d + 2)};
            const size_t candidate1 {pick_other(uniform1, nparticles, particle_idx)};
            const size_t candidate2 {pick_third(uniform2, nparticles, particle_idx, candidate1)};
            if(pbest_val[candidate1] < pbest_val[candidate2]){
                exemplar = candidate1;
            }
            else{
                exemplar = candidate2;
            }
            learns_from_others = true;
        }
        own_exemplars[d] = static_cast<std::uint32_t>(exemplar);
    }

    //Every particle must learn from at least one other particle. If none was chosen, use a random
    //other particle in one random dimension.
    if(!learns_from_others){
        const size_t d {scale_to_index(draw(3 * ndims), ndims)};
        const size_t other {pick_other(draw(3 * ndims + 1), nparticles, particle_idx)};
        own_exemplars[d] = static_cast<std::uint32_t>(other);
    }
}
