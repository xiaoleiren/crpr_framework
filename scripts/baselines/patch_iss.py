"""Minimal integration fixes against the pinned ISS-MAPF-LNS revision."""
from pathlib import Path
import sys

def replace_once(path, old, new):
    text=path.read_text(encoding="utf-8")
    if new and new not in old and new in text: return
    if not old in text and (not new or new in text): return
    if text.count(old)!=1: raise RuntimeError(f"Unexpected upstream source: {path}: {old[:60]}")
    path.write_text(text.replace(old,new),encoding="utf-8")

def patch(repo):
    repo=Path(repo)
    driver=repo/"src/driver.cpp"; lns=repo/"src/LNS.cpp"
    # Upstream local declarations shadow outer succ, preventing the output writer.
    replace_once(driver,"bool succ = lns.runML();","succ = lns.runML();")
    replace_once(driver,"bool succ = lns.run();","succ = lns.run();")
    replace_once(driver,"srand(std::random_device()());",'srand(vm["seed"].as<int>());')
    # vector<vector<float>> is NOT a contiguous float buffer expected by LightGBM.
    replace_once(lns,"LGBM_BoosterCreateFromModelfile(model_file.c_str(), &num_iterations, &booster);",
        """if (LGBM_BoosterCreateFromModelfile(model_file.c_str(), &num_iterations, &booster) != 0)
        throw std::runtime_error(LGBM_GetLastError());
    std::vector<float> flat_features;
    for (const auto& row : feature_matrix) flat_features.insert(flat_features.end(), row.begin(), row.end());""")
    replace_once(lns,"LGBM_BoosterPredictForMat(booster, feature_matrix.data(), C_API_DTYPE_FLOAT32, num_initial_solutions, 64, 1, \n                              C_API_PREDICT_NORMAL, 0, num_iterations, predict_parameters, &out_len, out_result);",
        """if (LGBM_BoosterPredictForMat(booster, flat_features.data(), C_API_DTYPE_FLOAT32, num_initial_solutions, 64, 1,
                              C_API_PREDICT_NORMAL, 0, num_iterations, predict_parameters, &out_len, out_result) != 0) {
        LGBM_BoosterFree(booster);
        throw std::runtime_error(LGBM_GetLastError());
    }
    LGBM_BoosterFree(booster);
    if (out_len != num_initial_solutions) throw std::runtime_error("Unexpected prediction count");
    std::cout << "ISS_ML_PREDICTION_OK candidates=" << out_len << std::endl;""")
    # A single steady-clock budget includes *all* candidate resets, generation,
    # validation, inference, and chosen-seed regeneration, not merely search.
    text=lns.read_text()
    if "CRPR_V41_WALL_ACCOUNTING" not in text:
        start=text.index("bool LNS::runML()")
        end=text.index("// Calculate medians",start)
        if "getBestRankedIndex" not in text[start:end]:
            raise RuntimeError("Unexpected ISS runML source")
        text=text[:start]+"""bool LNS::runML()
{
    // CRPR_V41_WALL_ACCOUNTING
    const unsigned repair_seed = rand();
    const auto ml_start = Time::now();
    const double total_limit = time_limit;
    auto elapsed = [&]() { return ((fsec)(Time::now() - ml_start)).count(); };
    auto remaining = [&]() { return total_limit - elapsed(); };
    for (int seed = 1; seed < num_initial_solutions + 1; seed++)
    {
        time_limit = remaining();
        if (time_limit <= 0) return false;
        srand((int) seed);
        if (!generateInitialSolution(true, seed)) return false;
        validateSolution();
    }
    if (remaining() <= 0) return false;
    start_time = Time::now();
    int best_seed = getBestRankedIndex(path_results + "/trained_ml_model.txt");
    prediction_time = ((fsec)(Time::now() - start_time)).count();
    time_limit = remaining();
    if (time_limit <= 0) return false;
    srand((int) best_seed);
    if (!generateInitialSolution(false, best_seed)) return false;
    runtime = elapsed();
    time_limit = total_limit;
    if (runtime >= time_limit) return false;
    std::cout << "ISS_ML_PRE_REPAIR_SECONDS=" << runtime << std::endl;
    srand(repair_seed);
    runALNS(num_lns_runs);
    return true;
}

"""+text[end:]
        lns.write_text(text)
    # Charge all initial candidate generation and inference to repair budget.
    replace_once(lns,"    while (runtime < time_limit && iteration_stats.size() <= num_of_iterations)\n    {\n        runtime = initial_solution_runtime + ((fsec)(Time::now() - start_time)).count();",
        "    const double runtime_before_repair = runtime;\n    while (runtime < time_limit && iteration_stats.size() <= num_of_iterations)\n    {\n        runtime = runtime_before_repair + ((fsec)(Time::now() - start_time)).count();")
    replace_once(lns,"generate_init_solutions_time(generate_init_solutions_time)","generate_init_solutions_time(0)")
    replace_once(lns,"prediction_time(prediction_time)","prediction_time(0)")
    text=lns.read_text()
    old="        runtime = initial_solution_runtime + ((fsec)(Time::now() - start_time)).count();"
    if old in text:
        if text.count(old)!=1: raise RuntimeError("Unexpected repair timing site")
        lns.write_text(text.replace(old,"        runtime = runtime_before_repair + ((fsec)(Time::now() - start_time)).count();"))
    # Use the Eigen3 imported target's include path rather than a distro path.
    for header in (repo/"inc").rglob("*.h"):
        text=header.read_text(encoding="utf-8")
        if "<eigen3/Eigen/" in text:
            header.write_text(text.replace("<eigen3/Eigen/","<Eigen/"),encoding="utf-8")
    cm=repo/"CMakeLists.txt"
    replace_once(cm,'    "../LightGBM/include"','    "${LIGHTGBM_INCLUDE_DIR}"')
    replace_once(cm,'-march=znver2','')
    replace_once(cm,'    "../LightGBM/lib_lightgbm.a"','    "${LIGHTGBM_LIBRARY}"')
    replace_once(cm,'target_link_libraries(lns','target_include_directories(lns PRIVATE ${Boost_INCLUDE_DIRS})\ntarget_link_libraries(lns')

if __name__=="__main__": patch(sys.argv[1])
