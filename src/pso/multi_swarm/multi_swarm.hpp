/**
 * @file multi_swarm.hpp
 * @author Lavya D. Ghanwat (Pizzaman2629)
 * @brief Multi-swarm methods of the particle swarm optimizer: several swarms that solve one problem
 * together.
 *
 *      Method              Swarms
 *      Single              one swarm with all dimensions (the standard)
 *      Cooperative         n_swarms part swarms
 *      CooperativeHybrid   n_swarms part swarms, then one full swarm
 *
 * A part swarm only optimizes some of the dimensions, a full swarm all of them. Both methods are by
 * van den Bergh and Engelbrecht (2004). Cooperative is their CPSO-S_K, CooperativeHybrid their
 * CPSO-H_K.
 *
 * Context: the objective needs a value for every dimension, but a particle of a part swarm only has
 * some of them. The others come from the context, a full point that consists of the global bests of
 * all part swarms. Example with 5 dimensions and 2 part swarms:
 *
 *      context                                     c0  c1  c2  c3  c4
 *      point of a particle x of swarm 0            x0  x1  x2  c3  c4
 *      point of a particle x of swarm 1            c0  c1  c2  x0  x1
 *
 * The swarms take turns. Each one moves and evaluates its particles, and then the context is
 * updated, so the next swarm already uses it. The value of the context never gets worse.
 *
 * Parallel swarms: with parallel_swarms all swarms move in the same turn, so they all use the
 * context of the previous iteration. This is a different algorithm with different results, and not
 * only another way to distribute the work. The parts that the swarms have improved were never
 * evaluated together, so the combined point is evaluated before it becomes the new context.
 *
 * Exchange (CooperativeHybrid): before its evaluation, one random particle of the full swarm is
 * placed on the context, and one of every part swarm on its part of the full swarm's global best.
 *
 * A swarm does not know about the others. How its particles move, its inertia method and its
 * learning method are the same as in a run with a single swarm.
 *
 * README.md in this folder has the details, and how to add a method.
 *
 * @version 0.1
 * @date 2027-01-02
 *
 * @copyright Copyright (c) 2027
 *
 */

#pragma once
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "../method_settings.hpp"

/**
 * @brief The available multi-swarm methods.
 */
enum class MultiSwarmMethod {
    Single,             //One swarm.
    Cooperative,        //CPSO-S_K: every swarm optimizes some of the dimensions.
    CooperativeHybrid,  //CPSO-H_K: the same, and one more swarm with all dimensions.
};


/**
 * @brief Multi-swarm settings of a run, as given by the user.
 *
 * Setting a parameter that the method does not use is an error, see resolve_multi_swarm.
 *
 *      settings.multi_swarm = MultiSwarmMethod::Cooperative;
 *      settings.multi_swarm.n_swarms = 6;
 */
struct MultiSwarmSettings {
    MultiSwarmMethod method {MultiSwarmMethod::Single};

    //Number of part swarms (K in the paper). Whole number from 1 to the number of dimensions.
    //Empty: about DIMS_PER_SWARM dimensions per swarm, see resolve_multi_swarm.
    std::optional<double> n_swarms {};
    //Switch, off by default: all swarms move at the same time instead of taking turns.
    std::optional<double> parallel_swarms {};

    MultiSwarmSettings() = default;
    MultiSwarmSettings(MultiSwarmMethod method_)
        : method(method_){
    }
};


/**
 * @brief Multi-swarm settings with all defaults filled in, as used during a run.
 *
 * Contains only plain values, so that it can be stored in memory shared between processes.
 */
struct MultiSwarmParameters {
    MultiSwarmMethod method {MultiSwarmMethod::Single};
    double n_swarms {0.0};         //Number of part swarms. 0 for Single.
    double parallel_swarms {0.0};  //1: all swarms move at the same time, 0: they take turns.
};


/**
 * @brief Properties of a multi-swarm method.
 */
struct MultiSwarmMethodInfo {
    MultiSwarmMethod method;
    std::string name;
    std::vector<MethodParameter> parameters;
    size_t min_particles;  //Smallest number of particles per swarm.
    bool has_parts;        //Whether there are part swarms, and therefore a context.
    bool has_full_swarm;   //Whether there is a swarm with all dimensions. It is the last one.
};

/**
 * @brief Properties of all multi-swarm methods, in the order of MultiSwarmMethod.
 */
const std::vector<MultiSwarmMethodInfo>& get_multi_swarm_methods();

/**
 * @brief Properties of one multi-swarm method.
 */
const MultiSwarmMethodInfo& get_multi_swarm_info(MultiSwarmMethod method);

/**
 * @brief The members of MultiSwarmSettings and MultiSwarmParameters by name.
 */
const std::vector<ParameterField<MultiSwarmSettings, MultiSwarmParameters>>&
get_multi_swarm_fields();

/**
 * @brief Find a multi-swarm method by its name, e.g. "cooperative".
 *
 * @throws std::invalid_argument if there is no method with this name.
 */
MultiSwarmMethod find_multi_swarm_method(const std::string& name);

//Default number of dimensions of a part swarm. The authors found about five to work best.
inline constexpr size_t DIMS_PER_SWARM {5};

/**
 * @brief Check the user's settings and fill in the default of n_swarms: ndims / DIMS_PER_SWARM
 * rounded up, but at least 2 if there are 2 dimensions.
 *
 * @param ndims Number of dimensions of the problem.
 * @throws std::invalid_argument if n_swarms is not used by the method, or not a whole number from 1
 * to ndims.
 */
MultiSwarmParameters resolve_multi_swarm(const MultiSwarmSettings& settings, size_t ndims);

/**
 * @brief The settings as text for console output, e.g. "single" or "cooperative(n_swarms=6)".
 */
std::string describe_multi_swarm(const MultiSwarmSettings& settings);

/**
 * @brief Number of swarms of a run, including the full swarm.
 */
size_t count_swarms(const MultiSwarmParameters& parameters);

/**
 * @brief Number of swarms that move at the same time: all with parallel_swarms, otherwise 1.
 */
size_t count_swarms_per_turn(const MultiSwarmParameters& parameters);


/**
 * @brief The dimensions and particles of one swarm of a run.
 */
struct SwarmPart {
    size_t first_dim;       //First dimension that the swarm optimizes.
    size_t ndims;           //Number of dimensions it optimizes, following each other.
    size_t first_particle;  //Number of its first particle, counted over all swarms of the run.
    bool needs_context;     //Whether the other dimensions come from the context.
};

/**
 * @brief The swarms of a run, in the order in which they take turns.
 *
 * The dimensions are split into n_swarms groups of neighbouring dimensions. If they cannot be split
 * equally, the first ndims % n_swarms groups have one dimension more than the others.
 *
 * @param ndims Number of dimensions of the problem.
 * @param nparticles Number of particles of every swarm.
 */
std::vector<SwarmPart> split_dimensions(
    const MultiSwarmParameters& parameters,
    size_t ndims,
    size_t nparticles
);


//Stands for no particle.
inline constexpr std::uint64_t NO_PARTICLE {std::numeric_limits<std::uint64_t>::max()};

/**
 * @brief The context that the part swarms share, and the state of the exchange.
 *
 * All values are stored in one contiguous block of memory_size doubles, and the members below are
 * views into it. The block is either owned by this object or provided by the caller, e.g. in memory
 * shared between processes. Without part swarms, the views are empty.
 *
 * It only changes in the serial phase, so all particles of a swarm use the same context.
 */
struct SwarmContext {
    std::vector<double> owned_memory;  //The block, if owned by this object. Otherwise empty.
    std::span<double> position;        //In unit hypercube coordinates, one value per dimension.
    std::span<double> physical;        //The same point in physical coordinates.
    std::span<double> value;           //Its objective value, +infinity at first. One element.
    //Exchange: particle of every swarm that is overwritten in its current turn, or NO_PARTICLE.
    std::span<std::uint64_t> overwritten_particle;

    /**
     * @brief Set up the views without initializing the values.
     *
     * @param shared_memory Existing block of memory_size doubles. It must outlive this object. If
     *                      nullptr, the object allocates its own block.
     */
    SwarmContext(
        const MultiSwarmParameters& parameters,
        size_t ndims,
        double* shared_memory
    );

    //Not copyable: the views of a copy would still point into the original's memory.
    SwarmContext(const SwarmContext&) = delete;
    SwarmContext& operator=(const SwarmContext&) = delete;

    /**
     * @brief Number of doubles needed. 0 without part swarms.
     */
    static size_t memory_size(const MultiSwarmParameters& parameters, size_t ndims);

    /**
     * @brief Replace the part of one swarm.
     *
     * @param part The swarm.
     * @param part_position New values in unit hypercube coordinates (part.ndims values).
     * @param search_lo Lower bounds of the part in physical coordinates (part.ndims values).
     * @param search_hi Upper bounds of the part in physical coordinates (part.ndims values).
     */
    void replace_part(
        const SwarmPart& part,
        const double* part_position,
        const std::vector<double>& search_lo,
        const std::vector<double>& search_hi
    );
};


/**
 * @brief Random number on [0, 1) that chooses the particle of a swarm to be overwritten.
 *
 * @param stream_start Start of the run's random stream (wyrand::stream_start).
 * @param nswarms Number of swarms of the run.
 */
double draw_exchange(
    std::uint64_t stream_start,
    int iteration,
    size_t swarm_idx,
    size_t nswarms
);
