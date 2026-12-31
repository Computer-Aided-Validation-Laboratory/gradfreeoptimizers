/**
 * @file pso_bindings.cpp
 * @author Lavya D. Ghanwat (Pizzaman2629)
 * @brief Python binding (pybind11) of the particle swarm optimizer and the C++ example problems.
 *
 * Defines the module gfo._pso. It is an internal interface: users call gfo.pso, which checks its
 * arguments and then calls one of these functions:
 *
 *  - optimize_python_objective : objective written in Python. Called once per iteration with an
 *                                array of shape (n, d), one row per particle.
 *  - optimize_problem          : one of the C++ example problems (gfo._pso.problems). No Python
 *                                code runs during the optimization.
 *  - worker functions          : Python objective on several processes, see pso_workers.hpp and
 *                                gfo/workers.py.
 *
 * Global interpreter lock (GIL): the optimizer runs without the GIL, so other Python threads can
 * continue. It is acquired for every call of a Python objective, which always happens on the thread
 * that started the run.
 *
 * Build with scripts/build.py, which places the module in src/gfo/.
 *
 * @version 0.1
 * @date 2026-11-16
 *
 * @copyright Copyright (c) 2026
 *
 */

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/iostream.h>

#include <chrono>
#include <cstring>
#include <iomanip>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "pso.hpp"
#include "pso_workers.hpp"
#include "exampleProblems/exampleProblems.hpp"

namespace py = pybind11;

namespace {

using Clock = std::chrono::steady_clock;
using InputArray = py::array_t<double, py::array::c_style | py::array::forcecast>;

//Minimum time between two checks for Ctrl+C in a C++ run. Each check acquires the GIL, which would
//be too slow in every iteration.
constexpr auto SIGNAL_CHECK_INTERVAL {std::chrono::milliseconds(100)};

py::array_t<double> to_numpy(const std::vector<double>& values){
    return py::array_t<double>(static_cast<py::ssize_t>(values.size()), values.data());
}


/**
 * @brief Iteration callback that stops a C++ run when the user presses Ctrl+C.
 *
 * Python only processes Ctrl+C while Python code runs, so long C++ runs have to check for it.
 */
struct SignalCheck {
    Clock::time_point last {Clock::now()};

    void operator()(int){
        const auto now {Clock::now()};
        if(now - last < SIGNAL_CHECK_INTERVAL){
            return;
        }
        last = now;
        py::gil_scoped_acquire gil;
        if(PyErr_CheckSignals() != 0){
            throw py::error_already_set();
        }
    }
};


/**
 * @brief Call fn without holding the GIL.
 *
 * If the run prints anything, std::cout is redirected to Python's sys.stdout, so the output also
 * appears in notebooks. The redirection acquires the GIL itself when it writes.
 */
template <typename Function>
PSOResult run_without_gil(const PSOSettings& settings, Function&& fn){
    std::optional<py::scoped_ostream_redirect> redirect;
    if(settings.verbose || settings.diagnostics){
        redirect.emplace();
    }

    py::gil_scoped_release release;
    return fn();
}


/**
 * @brief Call a vectorized Python objective and check what it returns. The caller must hold the
 * GIL.
 *
 * @param objective Python callable, gets an array of shape (n, dim).
 * @param X n positions (row-major, n x dim).
 * @param out Output: the n objective values.
 * @return Time spent in the objective, in seconds.
 * @throws py::type_error or py::value_error if the objective does not return n numbers.
 */
double call_batch_objective(
    const py::object& objective,
    const double* X,
    size_t n,
    size_t dim,
    double* out
){

    //Copy the positions, so the objective can keep or modify its argument.
    py::array_t<double> batch({static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(dim)});
    std::memcpy(batch.mutable_data(), X, n * dim * sizeof(double));

    const auto t0 {Clock::now()};
    py::object returned {objective(batch)};
    const double inner {std::chrono::duration<double>(Clock::now() - t0).count()};

    InputArray values {InputArray::ensure(returned)};
    if(!values){
        throw py::type_error(
            "The objective must return n numbers (one per row of X), got an object of type "
            + std::string(py::str(py::type::handle_of(returned).attr("__name__")))
        );
    }
    if(static_cast<size_t>(values.size()) != n || values.ndim() > 2){
        std::ostringstream message;
        message
            << "The objective got X with shape (" << n << ", " << dim << ") and must return " << n
            << " values (one per row), but returned " << values.size() << " value(s) with "
            << values.ndim()
            << " dimension(s). If your function takes a single point, "
               "pass vectorized=False to gfo.pso.";
        throw py::value_error(message.str());
    }
    std::memcpy(out, values.data(), n * sizeof(double));
    return inner;
}


/**
 * @brief Minimize a vectorized Python objective, see run_pso_batch.
 */
PSOResult optimize_python_objective(
    py::object objective,
    size_t d,
    const std::vector<double>& lo,
    const std::vector<double>& hi,
    const PSOSettings& settings
){

    if(!PyCallable_Check(objective.ptr())){
        throw py::type_error("objective must be callable: objective(X) -> n values");
    }

    //The objective is captured by reference: copying a Python object changes its reference count,
    //which is not allowed without the GIL.
    auto evaluate = [&objective](
        const double* X,
        size_t n,
        size_t dim,
        double* out
    ) -> double {
        py::gil_scoped_acquire gil;
        return call_batch_objective(objective, X, n, dim, out);
    };

    return run_without_gil(settings, [&]{
        return run_pso_batch(evaluate, d, lo, hi, settings);
    });
}


/**
 * @brief Minimize a C++ example problem, see run_pso.
 */
template <typename Problem>
PSOResult optimize_problem(
    const Problem& problem,
    size_t d,
    const std::vector<double>& lo,
    const std::vector<double>& hi,
    const PSOSettings& settings
){
    //Copy the problem, because Python code could change its parameters during the run.
    const Problem local {problem};
    return run_without_gil(settings, [&]{
        return run_pso(local, d, lo, hi, settings, SignalCheck{});
    });
}


/**
 * @brief Pointer to the data of a writable Python buffer, e.g. SharedMemory.buf.
 */
std::byte* get_shared_bytes(const py::buffer& memory){
    const py::buffer_info info {memory.request(true)};
    return static_cast<std::byte*>(info.ptr);
}


/**
 * @brief Take part in a run as a worker process, see pso_workers::run_worker.
 *
 * The GIL is held during the whole run, because a worker process has no other Python threads.
 *
 * @param memory Shared memory of the run.
 * @param objective Python callable.
 * @param vectorized If true, the objective gets all points of a group at once, shape (n, d).
 *                   Otherwise it gets one point at a time, shape (d,).
 * @return False if the run was aborted.
 */
bool run_python_worker(
    const py::buffer& memory,
    const py::object& objective,
    bool vectorized
){
    std::byte* shared {get_shared_bytes(memory)};

    auto evaluate_group = [&objective](
        const double* X,
        size_t n,
        size_t ndims,
        double* values
    ){
        call_batch_objective(objective, X, n, ndims, values);
    };
    auto evaluate_points = [&objective](
        const double* X,
        size_t n,
        size_t ndims,
        double* values
    ){
        for(size_t k = 0; k < n; ++k){
            //Copy the position, so the objective can keep or modify its argument.
            py::array_t<double> point(static_cast<py::ssize_t>(ndims));
            std::memcpy(point.mutable_data(), X + k * ndims, ndims * sizeof(double));
            const py::object returned {objective(point)};
            values[k] = PyFloat_AsDouble(returned.ptr());
            //PyFloat_AsDouble returns -1 on an error, but -1 can also be a valid value.
            if(values[k] == -1.0 && PyErr_Occurred()){
                throw py::error_already_set();
            }
        }
    };

    try{
        return vectorized ? pso_workers::run_worker(shared, evaluate_group)
                          : pso_workers::run_worker(shared, evaluate_points);
    }
    catch(...){
        //Stop the other workers, which would otherwise wait for this one forever.
        pso_workers::abort_run(shared);
        throw;
    }
}


/**
 * @brief Evaluate a C++ problem at several points, given as an array of shape (n, d).
 */
template <typename Problem>
py::array_t<double> evaluate_problem(const Problem& problem, const InputArray& points){
    if(points.ndim() != 2){
        throw py::value_error(
            "Expected points with shape (n, d), got " + std::to_string(points.ndim())
            + " dimension(s). Use points[np.newaxis, :] for a single point."
        );
    }

    const size_t n {static_cast<size_t>(points.shape(0))};
    const size_t d {static_cast<size_t>(points.shape(1))};
    py::array_t<double> values(static_cast<py::ssize_t>(n));
    double* out {values.mutable_data()};
    const double* rows {points.data()};
    {
        py::gil_scoped_release release;
        for(size_t k = 0; k < n; k++){
            out[k] = problem(rows + k * d, d);
        }
    }
    return values;
}


/**
 * @brief Create the Python class of a C++ example problem, with everything the problems have in
 * common.
 *
 * The class has the same interface as the Python problems in gfo.problems (see IProblem). The
 * constructor and the parameters of each problem are added separately.
 *
 * @param doc Docstring of the class.
 * @param fields Names of the parameters, in the order of the constructor.
 */
template <typename Problem>
py::class_<Problem> bind_problem(py::module_& m, const char* doc, std::vector<std::string> fields){
    py::class_<Problem> cls(m, Problem::name, doc);
    cls.attr("name") = Problem::name;
    cls.attr("fields") = py::cast(fields);
    cls.attr("f_opt") = Problem{}.f_opt();
    cls.def(
        "evaluate",
        &evaluate_problem<Problem>,
        py::arg("points"),
        "Evaluate every row of points, shape (n, d). Returns the n values, shape (n,)."
    );
    cls.def(
        "calc_x_opt",
        [](const Problem& p, size_t d){
            return to_numpy(std::vector<double>(d, p.x_opt()));
        },
        py::arg("d"),
        "Location of the known minimum in d dimensions, shape (d,)."
    );
    cls.def_readwrite("lo", &Problem::lo, "Default lower bound (every dimension).");
    cls.def_readwrite("hi", &Problem::hi, "Default upper bound (every dimension).");
    cls.def("__repr__", [](py::object self){
        std::string text {std::string(py::str(self.attr("name"))) + "("};
        bool first {true};
        for(py::handle field : self.attr("fields")){
            text += (first ? "" : ", ") + std::string(py::str(field)) + "="
                + std::string(py::repr(self.attr(field)));
            first = false;
        }
        return text + ")";
    });
    return cls;
}


std::string settings_repr(const PSOSettings& s){
    std::ostringstream out;
    out << "PSOSettings(iterations=" << s.iterations << ", particles=" << s.particles
        << ", inertia=" << describe_inertia(s.inertia)
        << ", learning=" << describe_learning(s.learning) << ", acceleration1=" << s.acceleration1
        << ", acceleration2=" << s.acceleration2 << ", max_velocity_rate=" << s.max_velocity_rate
        << ", initial_velocity_rate=" << s.initial_velocity_rate << ", seed=" << s.seed
        << ", default_bounds=" << (s.default_bounds ? "True" : "False")
        << ", backend=" << (s.backend == PSOBackend::Serial ? "SERIAL" : "CPU_PARALLEL")
        << ", threads=" << (s.threads ? std::to_string(*s.threads) : std::string("None"))
        << ", verbose=" << (s.verbose ? "True" : "False")
        << ", diagnostics=" << (s.diagnostics ? "True" : "False") << ", run_dir='" << s.run_dir
        << "', optimizer_dir='" << s.optimizer_dir
        << "', save_loss=" << (s.save_loss ? "True" : "False")
        << ", save_history=" << (s.save_history ? "True" : "False") << ")";
    return out.str();
}

} //namespace


PYBIND11_MODULE(_pso, m){

    m.doc() =
        "Particle swarm optimizer (C++) with Python and C++ objectives. "
        "Use gfo.pso(...) for the friendly interface.";

#ifdef _OPENMP
    m.attr("openmp") = true;
    m.attr("max_threads") = omp_get_max_threads();
#else
    m.attr("openmp") = false;
    m.attr("max_threads") = 1;
#endif

    //BACKEND.
    py::enum_<PSOBackend>(
        m,
        "PSOBackend",
        "How the particle loop runs: SERIAL (one thread) or CPU_PARALLEL (OpenMP)."
    )
        .value("SERIAL", PSOBackend::Serial)
        .value("CPU_PARALLEL", PSOBackend::CpuParallel);

    //INERTIA (used by gfo/inertia_settings.py).
    py::class_<InertiaSettings>(
        m,
        "InertiaSettings",
        "How the inertia weight is set. A parameter that is None gets the method's default."
    )
        .def(
            py::init([](const std::string& method){
                return InertiaSettings(find_inertia_method(method));
            }),
            py::arg("method")
        )
        .def(py::init<double>(), py::arg("weight"))
        .def_property_readonly(
            "method",
            [](const InertiaSettings& s){
                return get_inertia_methods().at(static_cast<size_t>(s.method)).name;
            }
        )
        .def_readwrite("weight", &InertiaSettings::weight)
        .def_readwrite("w_start", &InertiaSettings::w_start)
        .def_readwrite("w_end", &InertiaSettings::w_end)
        .def_readwrite("w_min", &InertiaSettings::w_min)
        .def_readwrite("w_max", &InertiaSettings::w_max)
        .def_readwrite("d1", &InertiaSettings::d1)
        .def_readwrite("d2", &InertiaSettings::d2)
        .def_readwrite("k", &InertiaSettings::k)
        .def_readwrite("oscillating_fraction", &InertiaSettings::oscillating_fraction)
        .def_readwrite("offset", &InertiaSettings::offset)
        .def_readwrite("w_initial", &InertiaSettings::w_initial)
        .def_readwrite("alpha", &InertiaSettings::alpha)
        .def_readwrite("beta", &InertiaSettings::beta)
        .def("__repr__", [](const InertiaSettings& s){
            return "InertiaSettings(" + describe_inertia(s) + ")";
        });
    py::implicitly_convertible<double, InertiaSettings>();
    m.def(
        "inertia_methods",
        []{
            py::dict methods;
            for(const auto& info : get_inertia_methods()){
                py::dict parameters;
                for(const auto& parameter : info.parameters){
                    parameters[py::str(parameter.name)] = parameter.default_value;
                }
                methods[py::str(info.name)] = parameters;
            }
            return methods;
        },
        "Every inertia method: {name: {parameter: default}}."
    );

    //LEARNING (used by gfo/learning_settings.py).
    py::class_<LearningSettings>(
        m,
        "LearningSettings",
        "What a particle learns from. A parameter that is None gets the method's default."
    )
        .def(
            py::init([](const std::string& method){
                return LearningSettings(find_learning_method(method));
            }),
            py::arg("method")
        )
        .def_property_readonly(
            "method",
            [](const LearningSettings& s){
                return get_learning_info(s.method).name;
            }
        )
        .def_readwrite("refreshing_gap", &LearningSettings::refreshing_gap)
        .def_readwrite("pc_min", &LearningSettings::pc_min)
        .def_readwrite("pc_max", &LearningSettings::pc_max)
        .def_readwrite("perturbation", &LearningSettings::perturbation)
        .def_readwrite("perturbation_inertia", &LearningSettings::perturbation_inertia)
        .def_readwrite("perturbation_std", &LearningSettings::perturbation_std)
        .def_readwrite("ranked_probabilities", &LearningSettings::ranked_probabilities)
        .def_readwrite("pc_max_start", &LearningSettings::pc_max_start)
        .def_readwrite("pc_max_end", &LearningSettings::pc_max_end)
        .def_readwrite("exploit_ratio", &LearningSettings::exploit_ratio)
        .def_readwrite("exploit_bound", &LearningSettings::exploit_bound)
        .def_readwrite("share_trials", &LearningSettings::share_trials)
        .def("__repr__", [](const LearningSettings& s){
            return "LearningSettings(" + describe_learning(s) + ")";
        });
    m.def(
        "learning_methods",
        []{
            py::dict methods;
            for(const auto& info : get_learning_methods()){
                py::dict parameters;
                for(const auto& parameter : info.parameters){
                    //Switches are shown as True and False.
                    if(parameter.is_switch){
                        parameters[py::str(parameter.name)] = parameter.default_value != 0.0;
                    }
                    else{
                        parameters[py::str(parameter.name)] = parameter.default_value;
                    }
                }
                methods[py::str(info.name)] = parameters;
            }
            return methods;
        },
        "Every learning method: {name: {parameter: default}}. The default inf means no limit."
    );

    //SETTINGS.
    py::class_<PSOSettings>(
        m,
        "PSOSettings",
        "Settings for one PSO run. Every field has a default."
    )
        .def(py::init<>())
        .def_readwrite("iterations", &PSOSettings::iterations)
        .def_readwrite("particles", &PSOSettings::particles)
        .def_readwrite("inertia", &PSOSettings::inertia)
        .def_readwrite("learning", &PSOSettings::learning)
        .def_readwrite("acceleration1", &PSOSettings::acceleration1)
        .def_readwrite("acceleration2", &PSOSettings::acceleration2)
        .def_readwrite("max_velocity_rate", &PSOSettings::max_velocity_rate)
        .def_readwrite("initial_velocity_rate", &PSOSettings::initial_velocity_rate)
        .def_readwrite("seed", &PSOSettings::seed)
        .def_readwrite("default_bounds", &PSOSettings::default_bounds)
        .def_readwrite("backend", &PSOSettings::backend)
        .def_readwrite("threads", &PSOSettings::threads)
        .def_readwrite("verbose", &PSOSettings::verbose)
        .def_readwrite("verbose_interval", &PSOSettings::verbose_interval)
        .def_readwrite("diagnostics", &PSOSettings::diagnostics)
        .def_readwrite("diagnostics_interval", &PSOSettings::diagnostics_interval)
        .def_readwrite("run_dir", &PSOSettings::run_dir)
        .def_readwrite("optimizer_dir", &PSOSettings::optimizer_dir)
        .def_readwrite("save_loss", &PSOSettings::save_loss)
        .def_readwrite("save_history", &PSOSettings::save_history)
        .def("__repr__", &settings_repr);

    //DIAGNOSTICS.
    py::class_<PSODiagnostics>(
        m,
        "PSODiagnostics",
        "Time spent in each section of a run (seconds)."
    )
        .def_readonly("total_s", &PSODiagnostics::total_s)
        .def_readonly("setup_s", &PSODiagnostics::setup_s)
        .def_readonly("swarm_s", &PSODiagnostics::swarm_s)
        .def_readonly("evaluate_s", &PSODiagnostics::evaluate_s)
        .def_readonly("objective_s", &PSODiagnostics::objective_s)
        .def_readonly("update_s", &PSODiagnostics::update_s)
        .def_readonly("best_s", &PSODiagnostics::best_s)
        .def_readonly("output_s", &PSODiagnostics::output_s)
        .def_readonly("evaluations", &PSODiagnostics::evaluations)
        .def_readonly("threads", &PSODiagnostics::threads)
        .def_readonly("batch", &PSODiagnostics::batch)
        .def_readonly("thread_times", &PSODiagnostics::thread_times)
        .def(
            "to_dict",
            [](const PSODiagnostics& s){
                py::dict out;
                out["total_s"] = s.total_s;
                out["setup_s"] = s.setup_s;
                out["swarm_s"] = s.swarm_s;
                out["evaluate_s"] = s.evaluate_s;
                out["objective_s"] = s.objective_s;
                out["update_s"] = s.update_s;
                out["best_s"] = s.best_s;
                out["output_s"] = s.output_s;
                out["evaluations"] = s.evaluations;
                out["threads"] = s.threads;
                out["batch"] = s.batch;
                out["thread_times"] = s.thread_times;
                return out;
            }
        )
        .def("__repr__", [](const PSODiagnostics& s){
            std::ostringstream out;
            out << "PSODiagnostics(total_s=" << s.total_s << ", swarm_s=" << s.swarm_s
                << ", evaluate_s=" << s.evaluate_s << ", objective_s=" << s.objective_s
                << ", evaluations=" << s.evaluations << ", threads=" << s.threads << ")";
            return out.str();
        });

    //RESULT.
    py::class_<PSOResult>(
        m,
        "PSOResult",
        "Result of a PSO run. Positions are in physical coordinates."
    )
        .def_property_readonly(
            "best_pos",
            [](const PSOResult& r){
                return to_numpy(r.best_pos);
            }
        )
        .def_readonly("best_val", &PSOResult::best_val)
        .def_property_readonly(
            "loss_history",
            [](const PSOResult& r){
                return to_numpy(r.loss_history);
            }
        )
        .def_property_readonly(
            "inertia_history",
            [](const PSOResult& r) -> std::optional<py::array_t<double>> {
                if(!r.inertia_history){
                    return std::nullopt;
                }
                return to_numpy(*r.inertia_history);
            },
            "Inertia weight of every iteration, NaN for iteration 0 (it has no velocity update). "
            "None if every particle has its own."
        )
        .def_readonly("evaluations", &PSOResult::evaluations)
        .def_readonly("diagnostics", &PSOResult::diagnostics)
        .def("__repr__", [](const PSOResult& r){
            std::ostringstream out;
            out << std::setprecision(10) << "<PSOResult best_val=" << r.best_val
                << " evaluations=" << r.evaluations << " time=" << std::setprecision(4)
                << r.diagnostics.total_s << "s>";
            return out.str();
        });

    //OPTIMIZERS.
    m.def(
        "optimize_python_objective",
        &optimize_python_objective,
        py::arg("objective"),
        py::arg("d"),
        py::arg("lo"),
        py::arg("hi"),
        py::arg("settings") = PSOSettings{},
        "Run PSO on a vectorized Python objective f(X) -> n values, "
        "X has shape (n, d) in physical coordinates."
    );

    //SHARED-MEMORY WORKERS (used by gfo/workers.py).
    m.def(
        "worker_memory_size",
        &pso_workers::memory_size,
        py::arg("settings"),
        py::arg("d"),
        py::arg("workers"),
        "Bytes of shared memory a worker run needs."
    );
    m.def(
        "prepare_worker_run",
        [](const py::buffer& memory,
           size_t d,
           const std::vector<double>& lo,
           const std::vector<double>& hi,
           const PSOSettings& settings,
           int workers,
           int threads_per_worker,
           size_t group_size){
            pso_workers::prepare_run(
                get_shared_bytes(memory),
                d,
                lo,
                hi,
                settings,
                workers,
                threads_per_worker,
                group_size
            );
        },
        py::arg("memory"),
        py::arg("d"),
        py::arg("lo"),
        py::arg("hi"),
        py::arg("settings"),
        py::arg("workers"),
        py::arg("threads_per_worker"),
        py::arg("group_size"),
        "Main program: write the settings and the initial swarm to the shared memory."
    );
    m.def(
        "run_worker",
        &run_python_worker,
        py::arg("memory"),
        py::arg("objective"),
        py::arg("vectorized"),
        "Worker process: take part in the run until it is finished. "
        "Returns False if it was aborted."
    );
    m.def(
        "keep_freed_memory",
        &pso_workers::keep_freed_memory,
        "Worker process: reuse freed memory instead of returning it to the system "
        "(Linux only, does nothing elsewhere)."
    );
    m.def(
        "abort_worker_run",
        [](const py::buffer& memory){
            pso_workers::abort_run(get_shared_bytes(memory));
        },
        py::arg("memory"),
        "Make every worker stop at its next group."
    );
    m.def(
        "collect_worker_run",
        [](const py::buffer& memory){
            return pso_workers::collect_run(get_shared_bytes(memory));
        },
        py::arg("memory"),
        "Main program: the result of a finished run."
    );

    //RANDOM STREAM: gives the tests access to the random numbers of the optimizer.
    m.def(
        "random_bits",
        [](unsigned long long seed, std::uint64_t start, size_t count){
            py::array_t<std::uint64_t> out(static_cast<py::ssize_t>(count));
            std::uint64_t* data {out.mutable_data()};
            const std::uint64_t stream {wyrand::stream_start(seed)};
            for(size_t k = 0; k < count; k++){
                data[k] = wyrand::draw_bits(stream, start + k);
            }
            return out;
        },
        py::arg("seed"),
        py::arg("start"),
        py::arg("count"),
        "Raw 64-bit numbers of the run's random stream (wyrand), "
        "positions start ... start + count - 1."
    );
    m.def(
        "standard_normals",
        [](const std::vector<double>& probabilities){
            std::vector<double> values;
            for(const double probability : probabilities){
                values.push_back(get_standard_normal(probability));
            }
            return to_numpy(values);
        },
        py::arg("probabilities"),
        "Standard normal numbers for uniform numbers on [0, 1), see distributions.hpp. "
        "For the tests."
    );
    m.def(
        "random_units",
        [](unsigned long long seed, std::uint64_t start, size_t count){
            std::vector<double> out(count);
            const std::uint64_t stream {wyrand::stream_start(seed)};
            for(size_t k = 0; k < count; k++){
                out[k] = wyrand::draw_unit(stream, start + k);
            }
            return to_numpy(out);
        },
        py::arg("seed"),
        py::arg("start"),
        py::arg("count"),
        "The same numbers as doubles on [0, 1), exactly as the engine uses them."
    );

    //EXAMPLE PROBLEMS.
    py::module_ pm = m.def_submodule(
        "problems",
        "C++ example problems. Same interface as gfo.problems (the Python versions)."
    );

    const problems::Sphere sphere_def {};
    bind_problem<problems::Sphere>(
        pm,
        "Sphere: convex, unimodal. f = sum (x - shift)^2.",
        {"shift", "lo", "hi"}
    )
        .def(
            py::init([](double shift, double lo, double hi){
                return problems::Sphere{.shift = shift, .lo = lo, .hi = hi};
            }),
            py::arg("shift") = sphere_def.shift,
            py::arg("lo") = sphere_def.lo,
            py::arg("hi") = sphere_def.hi
        )
        .def_readwrite("shift", &problems::Sphere::shift);

    const problems::Ellipsoid ellipsoid_def {};
    bind_problem<problems::Ellipsoid>(
        pm,
        "Ellipsoid: convex, ill conditioned. f = sum (k + 1)(x - shift)^2.",
        {"shift", "lo", "hi"}
    )
        .def(
            py::init([](double shift, double lo, double hi){
                return problems::Ellipsoid{.shift = shift, .lo = lo, .hi = hi};
            }),
            py::arg("shift") = ellipsoid_def.shift,
            py::arg("lo") = ellipsoid_def.lo,
            py::arg("hi") = ellipsoid_def.hi
        )
        .def_readwrite("shift", &problems::Ellipsoid::shift);

    const problems::Rosenbrock rosenbrock_def {};
    bind_problem<problems::Rosenbrock>(
        pm,
        "Rosenbrock: non-convex curved valley. Minimum at x = shift + a.",
        {"shift", "a", "b", "lo", "hi"}
    )
        .def(
            py::init([](double shift, double a, double b, double lo, double hi){
                return problems::Rosenbrock{.shift = shift, .a = a, .b = b, .lo = lo, .hi = hi};
            }),
            py::arg("shift") = rosenbrock_def.shift,
            py::arg("a") = rosenbrock_def.a,
            py::arg("b") = rosenbrock_def.b,
            py::arg("lo") = rosenbrock_def.lo,
            py::arg("hi") = rosenbrock_def.hi
        )
        .def_readwrite("shift", &problems::Rosenbrock::shift)
        .def_readwrite("a", &problems::Rosenbrock::a)
        .def_readwrite("b", &problems::Rosenbrock::b);

    const problems::Rastrigin rastrigin_def {};
    bind_problem<problems::Rastrigin>(
        pm,
        "Rastrigin: non-convex, multimodal grid of local minima.",
        {"shift", "amplitude", "lo", "hi"}
    )
        .def(
            py::init([](double shift, double amplitude, double lo, double hi){
                return problems::Rastrigin{
                    .shift = shift,
                    .amplitude = amplitude,
                    .lo = lo,
                    .hi = hi
                };
            }),
            py::arg("shift") = rastrigin_def.shift,
            py::arg("amplitude") = rastrigin_def.amplitude,
            py::arg("lo") = rastrigin_def.lo,
            py::arg("hi") = rastrigin_def.hi
        )
        .def_readwrite("shift", &problems::Rastrigin::shift)
        .def_readwrite("amplitude", &problems::Rastrigin::amplitude);

    const problems::Ackley ackley_def {};
    bind_problem<problems::Ackley>(
        pm,
        "Ackley: non-convex, shallow local minima around one narrow basin.",
        {"shift", "a", "b", "c", "lo", "hi"}
    )
        .def(
            py::init([](double shift, double a, double b, double c, double lo, double hi){
                return problems::Ackley{
                    .shift = shift,
                    .a = a,
                    .b = b,
                    .c = c,
                    .lo = lo,
                    .hi = hi
                };
            }),
            py::arg("shift") = ackley_def.shift,
            py::arg("a") = ackley_def.a,
            py::arg("b") = ackley_def.b,
            py::arg("c") = ackley_def.c,
            py::arg("lo") = ackley_def.lo,
            py::arg("hi") = ackley_def.hi
        )
        .def_readwrite("shift", &problems::Ackley::shift)
        .def_readwrite("a", &problems::Ackley::a)
        .def_readwrite("b", &problems::Ackley::b)
        .def_readwrite("c", &problems::Ackley::c);

    const problems::Griewank griewank_def {};
    bind_problem<problems::Griewank>(
        pm,
        "Griewank: non-convex, couples dimensions through a product.",
        {"shift", "scale", "lo", "hi"}
    )
        .def(
            py::init([](double shift, double scale, double lo, double hi){
                return problems::Griewank{.shift = shift, .scale = scale, .lo = lo, .hi = hi};
            }),
            py::arg("shift") = griewank_def.shift,
            py::arg("scale") = griewank_def.scale,
            py::arg("lo") = griewank_def.lo,
            py::arg("hi") = griewank_def.hi
        )
        .def_readwrite("shift", &problems::Griewank::shift)
        .def_readwrite("scale", &problems::Griewank::scale);

    const problems::Schwefel schwefel_def {};
    bind_problem<problems::Schwefel>(
        pm,
        "Schwefel: non-convex and deceptive. Minimum at x = 420.9687 + shift.",
        {"shift", "lo", "hi"}
    )
        .def(
            py::init([](double shift, double lo, double hi){
                return problems::Schwefel{.shift = shift, .lo = lo, .hi = hi};
            }),
            py::arg("shift") = schwefel_def.shift,
            py::arg("lo") = schwefel_def.lo,
            py::arg("hi") = schwefel_def.hi
        )
        .def_readwrite("shift", &problems::Schwefel::shift);

    //One optimize_problem overload per problem type (pybind11 picks the matching one).
    const char* problem_doc {
        "Run PSO on a C++ example problem. "
        "The whole run stays in C++ with every particle evaluated in parallel."
    };
    m.def(
        "optimize_problem",
        &optimize_problem<problems::Sphere>,
        py::arg("problem"),
        py::arg("d"),
        py::arg("lo"),
        py::arg("hi"),
        py::arg("settings") = PSOSettings{},
        problem_doc
    );
    m.def(
        "optimize_problem",
        &optimize_problem<problems::Ellipsoid>,
        py::arg("problem"),
        py::arg("d"),
        py::arg("lo"),
        py::arg("hi"),
        py::arg("settings") = PSOSettings{},
        problem_doc
    );
    m.def(
        "optimize_problem",
        &optimize_problem<problems::Rosenbrock>,
        py::arg("problem"),
        py::arg("d"),
        py::arg("lo"),
        py::arg("hi"),
        py::arg("settings") = PSOSettings{},
        problem_doc
    );
    m.def(
        "optimize_problem",
        &optimize_problem<problems::Rastrigin>,
        py::arg("problem"),
        py::arg("d"),
        py::arg("lo"),
        py::arg("hi"),
        py::arg("settings") = PSOSettings{},
        problem_doc
    );
    m.def(
        "optimize_problem",
        &optimize_problem<problems::Ackley>,
        py::arg("problem"),
        py::arg("d"),
        py::arg("lo"),
        py::arg("hi"),
        py::arg("settings") = PSOSettings{},
        problem_doc
    );
    m.def(
        "optimize_problem",
        &optimize_problem<problems::Griewank>,
        py::arg("problem"),
        py::arg("d"),
        py::arg("lo"),
        py::arg("hi"),
        py::arg("settings") = PSOSettings{},
        problem_doc
    );
    m.def(
        "optimize_problem",
        &optimize_problem<problems::Schwefel>,
        py::arg("problem"),
        py::arg("d"),
        py::arg("lo"),
        py::arg("hi"),
        py::arg("settings") = PSOSettings{},
        problem_doc
    );
}
