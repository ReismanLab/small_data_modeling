# How to distrust this code

A test suite written by whoever wrote the code can only fail in ways that author
anticipated. Mine passes 62 tests, which tells you the code does what I *think*
it does — not that what I think is right. This document is for establishing the
second thing.

Worth knowing before you start: the first run in an environment with real RDKit
found two bugs in `stereo.py`, in exactly the place §4 below said to look. Both
are fixed and have regression tests. That is the process working, not a reason
to trust the rest — the same argument applies to every unexercised path.

Work through it in order. Each section is a way of not taking my word for it.

## 0. Install

```bash
cd ~/Desktop/NN_workflow
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # pinned to the BUNNY modeling.yml
pip install -r requirements-dev.txt      # pytest, jupyterlab, jupytext
```

`scikit-learn` is pinned to 1.7.2 deliberately — the version the published
models were built with. If pip resolves something else, reproducing coefficients
in M1c stops being meaningful.

ROBERT is a separate install, and not needed until you run a model search:

```bash
pip install robert
```

Then confirm the suite passes on *your* machine, with real RDKit and
scikit-learn rather than the numpy-only environment I had:

```bash
python tests/test_layer.py     # 62 tests, no pytest needed
pytest tests/ -q               # same, if you prefer
python selftest.py             # the older end-to-end path
```

## 1. Run the examples

```bash
python make_notebooks.py       # examples/*.py -> notebooks/*.ipynb (gitignored)
jupyter lab notebooks/
```

| Notebook | What it lets you check |
|---|---|
| `01_ee_and_ddg` | ΔΔG‡ against SI Table S15 by hand; the error bars diverging near 100% ee; what happens to `>99` and `n.d.` |
| `02_stereo_checks` | the mirror test on real BiOx and PyOx SMILES, with actual RDKit; a deliberately corrupted enantiomer pair. Asserts its own verdicts, so it fails loudly; also run in CI |
| `03_splits_and_noise` | how much a row-wise split would flatter a model, versus grouped; pooled σ and the R²_max ceiling |
| `04_mlr_and_baselines` | sparse MLR recovering a planted model; the gap-penalty sensitivity; descriptors losing to a ligand-class baseline |

Every example prints numbers you can check independently. Where a claim is
checkable by hand, the notebook says how.

## 2. Break it on purpose

This is the most valuable thing you can do, and it takes twenty minutes. Make
each change, run `./.venv/bin/python tests/test_layer.py`, and confirm the
*named* test fails. **A mutation that does not break a test means that test is decoration.**

Three of the rows below were added *because* the first version of their test
survived its own mutation. Two are worth knowing about: `n_candidates` had to be
mutated in the selector registry rather than in `sparse_mlr.DEFAULT_BEAM_WIDTH`,
because the registry literal is the real default; and the backward-step test had
to be rewritten at 4 terms with a small beam, because at the selector's default
of 3 terms with pairs enumerated exhaustively the backward step provably cannot
contribute and *any* test written there passes with it deleted.

Three of the rows below were added *because* the first version of their test
survived its own mutation. Two are worth knowing about: `n_candidates` had to be
mutated in the selector registry rather than in `sparse_mlr.DEFAULT_BEAM_WIDTH`,
because the registry literal is the real default; and the backward-step test had
to be rewritten at 4 terms with a small beam, because at the selector's default
of 3 terms with pairs enumerated exhaustively the backward step provably cannot
contribute and *any* test written there passes with it deleted.

| Change | File | Test that must fail |
|---|---|---|
| `R_KCAL = 1.987e-3` → `8.314e-3` (kJ not kcal) | `thermo.py` | `test_ddg_matches_the_published_values` |
| `DEFAULT_TEMPERATURE_K` → `273.15` | `thermo.py` | `test_ddg_matches_the_published_values` |
| `EE_REFUSE = 100.0` → `101.0` | `thermo.py` | `test_ddg_refuses_the_singularity` |
| in `parse_ee`, drop the `s[0] in "><≥≤"` branch | `thermo.py` | `test_parse_ee_handles_real_spreadsheets` |
| in `invert_tags`, remove the `\x00` placeholder step | `stereo.py` | `test_invert_tags_is_an_involution` |
| in `analyse`, `key = chem.canonical_smiles(lg) or lg` → `key = lg` | `stereo.py` | `test_pair_is_found_when_the_user_smiles_are_not_canonical` |
| in `_ortho_is_crowded`, `return True` immediately | `stereo.py` | `test_freely_rotating_biaryls_are_not_called_undecidable` |
| in `cv_predictions`, `if prepare is None:` → `if True:` | `modeling.py` | `test_selection_is_refitted_inside_every_fold` |
| in `cv_folds`, `if groups is not None:` → `if False:` | `modeling.py` | `test_inner_cv_never_splits_a_ligand` |
| in `_group_holdout`, `if by_ligand:` → `if False:` | `workflows.py` | `test_every_outer_split_is_grouped_by_ligand` |
| in `resolve`, `mirror = stereo.mirror_smiles(k)` → `mirror = None` | `features.py` | `test_a_ligand_is_served_by_its_mirror_image` |
| in `rows_for`, drop the `if via_mirror and handed:` blanking | `features.py` | `test_handed_descriptors_are_not_carried_across_a_reflection` |
| in `analyse`, change `(a > 0) == (b > 0)` to `!=` | `stereo.py` | `test_enantiomer_pair_with_the_same_sign_blocks` |
| in `fold`, return `folded: True` regardless of `blocked` | `stereo.py` | `test_enantiomer_pair_with_the_same_sign_blocks` |
| in `NameMap.build`, drop the `while safe in to_original` loop | `names.py` | `test_colliding_names_stay_distinct_and_are_recorded` |
| in `swap_groups`, replace `out[m].update(...)` with `out[m] = set(...)` | `names.py` | `test_swap_groups_overlap_across_axes` |
| `MIN_DF = 5` → `1` | `replicates.py` | `test_noise_floor_is_suppressed_when_barely_estimated` |
| in `summarise`, use `np.mean([sd²])` instead of pooling | `replicates.py` | `test_pooled_sigma_recovers_planted_noise` (usually) |
| in `_fold`, delete the `overlap` assertion | `splits.py` | `test_no_ligand_is_ever_on_both_sides` |
| in `_rows_for`, index rows rather than groups | `splits.py` | `test_no_ligand_is_ever_on_both_sides` |
| in `collinear`, `return False` immediately | `sparse_mlr.py` | `test_intra_model_collinearity_is_enforced` |
| in `Scaler.fit`, fit on all rows not train | `sparse_mlr.py` | `test_scaler_is_fitted_on_training_rows_only` |
| in `prepare`, remove the `gaps.sum()` check | `robert_io.py` | `test_handoff_refuses_missing_descriptors` |
| `FIXED_ARGS["auto_fill"]` → `True` | `robert_io.py` | `test_handoff_writes_sanitised_csvs` |
| in `read_table`, default `header="auto"` → `0` | `ingest.py` | `test_a_numeric_index_row_above_the_header_is_found` |
| in `_header_likeness`, score the rows below instead of the boundary | `ingest.py` | `test_a_text_entry_in_the_first_data_row_does_not_move_the_header` |
| in the `manual` branch, let the rows/3 cap trim the list | `workflows.py` | `test_a_chemists_descriptor_list_is_used_exactly_as_given` |
| in the `manual` branch, drop the `not_available` warning | `workflows.py` | `test_a_chemists_descriptor_list_is_used_exactly_as_given` |
| in `swap_trials`, return the flat `refine_trials_estimate` | `runtime.py` | `test_the_swap_trial_count_is_taken_from_the_group_sizes` |
| in `n_kept`, ignore `n_best_scope` | `runtime.py` | `test_the_swap_trial_count_is_taken_from_the_group_sizes` |
| in the `manual` branch, let the rows/3 cap trim the list | `workflows.py` | `test_a_chemists_descriptor_list_is_used_exactly_as_given` |
| in the `manual` branch, drop the `not_available` warning | `workflows.py` | `test_a_chemists_descriptor_list_is_used_exactly_as_given` |
| in `swap_trials`, return the flat `refine_trials_estimate` | `runtime.py` | `test_the_swap_trial_count_is_taken_from_the_group_sizes` |
| in `n_kept`, ignore `n_best_scope` | `runtime.py` | `test_the_swap_trial_count_is_taken_from_the_group_sizes` |
| in the `manual` branch, let the rows/3 cap trim the list | `workflows.py` | `test_a_chemists_descriptor_list_is_used_exactly_as_given` |
| in the `manual` branch, drop the `not_available` warning | `workflows.py` | `test_a_chemists_descriptor_list_is_used_exactly_as_given` |
| in `swap_trials`, return the flat `refine_trials_estimate` | `runtime.py` | `test_the_swap_trial_count_is_measured_not_guessed` |
| in `n_kept`, ignore `n_best_scope` | `runtime.py` | `test_the_swap_trial_count_is_measured_not_guessed` |
| in `apply`, return `_minmax(df[cols])` instead of `df[cols]` | `prefilter.py` | `test_the_variance_filter_returns_unscaled_descriptors` |
| in `apply`, set `dropped_const = []` (keep only the scaled-variance rule) | `prefilter.py` | `test_the_two_variance_rules_catch_different_failures` |
| in `swap_candidates`, fall back to `groups` for `correlated_twins` | `refine.py` | `test_swaps_come_from_the_pruned_near_duplicates_not_the_whole_group` |
| in `transform_extra`, rescale on the rows given rather than the fitted stats | `workflows.py` | `test_a_pruned_descriptor_comes_back_on_the_training_scale` |
| in `leave_one_out`, key on the row index instead of `groups` | `cobra.py` | `test_cobra_leaves_out_a_ligand_not_a_row` |
| in `extrapolate`, hold out a random few instead of `argsort(y)[-k:]` | `cobra.py` | `test_cobra_extrapolation_holds_out_the_best_not_a_random_few` |
| in `y_scrambling`, permute a descriptor column instead of `y` | `cobra.py` | `test_cobra_y_scrambling_permutes_the_outcome_and_nothing_else` |
| in `cv_folds`, skip the balanced branch (back to bare `GroupKFold`) | `modeling.py` | `test_the_inner_cv_is_grouped_balanced_and_depends_on_the_seed` |
| in `cv_folds`, rotate the deal instead of shuffling inside blocks | `modeling.py` | `test_a_repeated_cv_reports_its_own_spread` |
| in `choose_cv`, always return 5-fold | `modeling.py` | `test_leave_one_ligand_out_is_chosen_when_k_fold_would_be_a_coin_flip` |
| in `y_equidistant`, permute the ligands instead of ordering by outcome | `workflows.py` | `test_the_y_equidistant_split_is_not_the_binned_one` |
| in `refine_model`, set `min_gain = 0.005` | `refine.py` | `test_refinement_will_not_accept_a_gain_smaller_than_its_own_noise` |
| in `selection_pool`, return `Xp_aug` for every method | `pipeline.py` | `test_an_automatic_selector_is_not_offered_the_pruned_twins` |
| in `selection_pool`, return `Xp` for every method | `pipeline.py` | `test_an_automatic_selector_is_not_offered_the_pruned_twins` |
| in `prefilter.apply`, record `twin_of` as `{}` | `prefilter.py` | `test_only_surviving_descriptors_are_offered_and_their_twins_are_the_alternatives` |
| in `transform_extra`, skip the rescaling | `workflows.py` | `test_the_chemists_pick_of_a_pruned_twin_reaches_the_model` |
| in `apply`, return `_minmax(df[cols])` instead of `df[cols]` | `prefilter.py` | `test_the_variance_filter_returns_unscaled_descriptors` |
| in `apply`, set `dropped_const = []` (keep only the scaled-variance rule) | `prefilter.py` | `test_the_two_variance_rules_catch_different_failures` |
| in `swap_candidates`, fall back to `groups` for `correlated_twins` | `refine.py` | `test_swaps_come_from_the_pruned_near_duplicates_not_the_whole_group` |
| in `transform_extra`, rescale on the rows given rather than the fitted stats | `workflows.py` | `test_a_pruned_descriptor_comes_back_on_the_training_scale` |
| in `leave_one_out`, key on the row index instead of `groups` | `cobra.py` | `test_cobra_leaves_out_a_ligand_not_a_row` |
| in `extrapolate`, hold out a random few instead of `argsort(y)[-k:]` | `cobra.py` | `test_cobra_extrapolation_holds_out_the_best_not_a_random_few` |
| in `y_scrambling`, permute a descriptor column instead of `y` | `cobra.py` | `test_cobra_y_scrambling_permutes_the_outcome_and_nothing_else` |
| in `cv_folds`, skip the balanced branch (back to bare `GroupKFold`) | `modeling.py` | `test_the_inner_cv_is_grouped_balanced_and_depends_on_the_seed` |
| in `cv_folds`, rotate the deal instead of shuffling inside blocks | `modeling.py` | `test_a_repeated_cv_reports_its_own_spread` |
| in `choose_cv`, always return 5-fold | `modeling.py` | `test_leave_one_ligand_out_is_chosen_when_k_fold_would_be_a_coin_flip` |
| in `y_equidistant`, permute the ligands instead of ordering by outcome | `workflows.py` | `test_the_y_equidistant_split_is_not_the_binned_one` |
| in `refine_model`, set `min_gain = 0.005` | `refine.py` | `test_refinement_will_not_accept_a_gain_smaller_than_its_own_noise` |
| in `selection_pool`, return `Xp_aug` for every method | `pipeline.py` | `test_an_automatic_selector_is_not_offered_the_pruned_twins` |
| in `selection_pool`, return `Xp` for every method | `pipeline.py` | `test_an_automatic_selector_is_not_offered_the_pruned_twins` |
| in `prefilter.apply`, record `twin_of` as `{}` | `prefilter.py` | `test_only_surviving_descriptors_are_offered_and_their_twins_are_the_alternatives` |
| in `transform_extra`, skip the rescaling | `workflows.py` | `test_the_chemists_pick_of_a_pruned_twin_reaches_the_model` |
| in `cv_folds`, skip the balanced branch (back to bare `GroupKFold`) | `modeling.py` | `test_the_inner_cv_is_grouped_balanced_and_depends_on_the_seed` |
| in `cv_folds`, rotate the deal instead of shuffling inside blocks | `modeling.py` | `test_a_repeated_cv_reports_its_own_spread` |
| in `choose_cv`, always return 5-fold | `modeling.py` | `test_leave_one_ligand_out_is_chosen_when_k_fold_would_be_a_coin_flip` |
| in `y_equidistant`, permute the ligands instead of ordering by outcome | `workflows.py` | `test_the_y_equidistant_split_is_not_the_binned_one` |
| in `refine_model`, set `min_gain = 0.005` | `refine.py` | `test_refinement_will_not_accept_a_gain_smaller_than_its_own_noise` |
| in `selection_pool`, return `Xp_aug` for every method | `pipeline.py` | `test_an_automatic_selector_is_not_offered_the_pruned_twins` |
| in `selection_pool`, return `Xp` for every method | `pipeline.py` | `test_an_automatic_selector_is_not_offered_the_pruned_twins` |
| in `prefilter.apply`, record `twin_of` as `{}` | `prefilter.py` | `test_only_surviving_descriptors_are_offered_and_their_twins_are_the_alternatives` |
| in `transform_extra`, skip the rescaling | `workflows.py` | `test_the_chemists_pick_of_a_pruned_twin_reaches_the_model` |
| in `selection_pool`, return `Xp_aug` for every method | `pipeline.py` | `test_an_automatic_selector_is_not_offered_the_pruned_twins` |
| in `selection_pool`, return `Xp` for every method | `pipeline.py` | `test_an_automatic_selector_is_not_offered_the_pruned_twins` |
| in `prefilter.apply`, record `twin_of` as `{}` | `prefilter.py` | `test_only_surviving_descriptors_are_offered_and_their_twins_are_the_alternatives` |
| in `transform_extra`, skip the rescaling | `workflows.py` | `test_the_chemists_pick_of_a_pruned_twin_reaches_the_model` |
| in `build_clean_table`, `if "ee" in out.columns:` → `if False and ...` | `ingest.py` | `test_ddg_is_derived_from_ee_and_offered_as_an_outcome` |
| `MODELLABLE_OUTCOMES = OUTCOME_KINDS + DERIVED_OUTCOMES` → `= OUTCOME_KINDS` | `ingest.py` | `test_ddg_is_derived_from_ee_and_offered_as_an_outcome` |
| drop the `ddg` → `ddg_in_file` rename | `ingest.py` | `test_a_ddg_column_in_the_file_is_not_modelled` |
| in the stepwise branch, `criterion="press"` → `"validation"` | `workflows.py` | `test_stepwise_reports_the_ensemble_not_only_the_winner` |
| in `score_subset`, `q2 = _press_from(...)` → `q2 = r2(y_tr, fitted)` | `sparse_mlr.py` | `test_stepwise_stops_before_max_terms_when_press_does_not_improve` |
| in `_solve_with_leverage`, return `np.zeros(len(y))` for the leverage | `sparse_mlr.py` | `test_press_agrees_with_refitting_leave_one_out` |
| in `search`, `if backward:` → `if False:` | `sparse_mlr.py` | `test_the_backward_step_reaches_subsets_the_forward_path_cannot` |
| in `consider`, the `collinear(...)` guard → `if False:` | `sparse_mlr.py` | `test_stepwise_refuses_a_collinear_pair_inside_one_model` |
| in the stepwise branch, `record["prescreened_to"]` → `record["_prescreened_to"]` | `workflows.py` | `test_stepwise_prescreen_is_recorded_with_the_r_at_the_cut` |
| selector params `"n_candidates": 30` → `7` | `workflows.py` | `test_stepwise_reports_the_ensemble_not_only_the_winner` |
| in `battery`, `out["pcs_unavailable"] = unavailable` → `= {}` | `cobra.py` | `test_cobra_pcs_reports_all_twelve_metrics_or_says_why` |
| drop `"ran": True` from `bootstrap`'s return | `cobra.py` | `test_cobra_pcs_reports_all_twelve_metrics_or_says_why` |
| `"n_cobra": None` → `5` in `DEFAULT_SPEC` | `pipeline.py` | `test_cobra_runs_on_every_kept_model_by_default` |
| in `count_fits`, `cobra_per_model, n_cobra_models = 0, 0` | `runtime.py` | `test_runtime_estimate_counts_the_cobra_battery_and_the_selection` |
| in `selection_calls`, `perms = 0` | `runtime.py` | `test_runtime_estimate_counts_the_cobra_battery_and_the_selection` |
| in `cobra_axis_values`, error norm `1 - v/range` → `v/range` | `plots.py` | `test_the_cobra_radar_normalisation_points_outward_for_better` |
| in `clean_project_name`, `return text[:MAX]` → `return text` | `sessions.py` | `test_a_project_name_is_cleaned_but_never_used_as_an_identifier` |
| in `_labels_for`, `label = registry.get(k)...` → `label = k` | `pipeline.py` | `test_list_runs_reports_design_labels_not_registry_keys` |
| `ols` label → `"Linear regression (OLS)"` | `modeling.py` | `test_the_mvlr_model_is_named_for_what_it_is` |
| in `apply_test_size`, `return dict(params or {})` (never inject the fraction) | `workflows.py` | `test_one_hold_out_fraction_reaches_every_split_that_can_use_it` |
| in `apply_test_size`, drop the `honours_test_size(...) is False` guard | `workflows.py` | `test_a_split_that_cannot_follow_the_fraction_is_not_given_one` |
| in `make_split`, delete the `honours_test_size` / `achieved_test_fraction` block | `workflows.py` | `test_every_split_records_the_fraction_it_actually_achieved` |
| in `clean_test_size`, drop the `MIN_TEST_SIZE <= v <= MAX_TEST_SIZE` check | `workflows.py` | `test_the_default_hold_out_is_eighty_twenty` |
| in `recipe_scales`, `return True` immediately | `workflows.py` | `test_a_model_that_needs_scaling_is_refused_an_unscaled_recipe` |
| drop `"needs_scaling": True` from `ridge` | `modeling.py` | `test_a_model_that_needs_scaling_is_refused_an_unscaled_recipe` |
| drop `"kind"` / `"supervised"` from `correlation_top_k` | `workflows.py` | `test_top_k_by_correlation_is_a_supervised_selector_not_preprocessing` |
| in `curve`, ignore the `include` argument | `prefilter.py` | `test_the_correlation_curve_can_be_asked_for_the_chosen_threshold_exactly` |
| in `prefilter_curve`, delete the `js_on_event("tap", ...)` callback | `interactive.py` | `test_the_correlation_curve_can_be_asked_for_the_chosen_threshold_exactly` |
| in `check_grouping`, set `shared = []` before returning | `workflows.py` | `test_every_split_verifies_grouping_rather_than_asserting_it`, `test_check_grouping_detects_a_ligand_on_both_sides` |
| in `merit`, `return np.abs(v) if ... else v` → `return v` | `cobra.py` | `test_the_best_ligands_are_the_most_selective_either_way`, `test_the_campaign_threshold_is_not_inverted_by_a_negative_best` |
| in `extrapolate`, `_by_ligand(n, groups)` → `_by_ligand(n, None)` | `cobra.py` | `test_cobra_extrapolation_holds_out_whole_ligands` |
| in `optimisation_cycles`, `_by_ligand(n, groups)` → `_by_ligand(n, None)` | `cobra.py` | `test_the_campaign_never_trains_on_a_replicate_of_a_ligand_it_scores` |
| in `pooled_r2`, `sst` over `y` instead of `yk` | `modeling.py` | `test_cv_r2_uses_one_row_set_for_both_sums` |
| in `cv_folds`, `k = min(n_folds, len(uniq))` → `k = n_folds` | `modeling.py` | `test_the_reported_fold_count_is_the_count_that_ran` |
| in `check_selector_grouping`, `return` before the row/ligand test | `pipeline.py` | `test_a_row_wise_press_criterion_is_refused_when_replicates_are_kept` |
| in `coverage_for`, `n_absent_cells = 0` | `features.py` | `test_missing_descriptor_percentages_count_absent_ligands_too` |
| in `build_matrix`, `elif drop_incomplete_columns:` → `elif False:` | `features.py` | `test_dropping_incomplete_descriptors_keeps_every_ligand` |
| in `build_matrix`, ignore `keep_columns` | `features.py` | `test_a_saved_model_is_predicted_with_the_columns_it_was_fitted_on` |
| drop `"drop_cols"` from the `build_feature_matrix` memo params | `pipeline.py` | `test_the_column_discard_is_part_of_the_cache_key` |
| in `assess`, `vifs = _vif(A)` → `vifs = [1.0 ...]` | `collinearity.py` | `test_collinearity_reports_a_high_vif_when_no_pair_is_correlated` |
| add `"loo"` to `AUTO_REQUESTS` | `modeling.py` | `test_an_explicit_leave_one_ligand_out_is_not_read_as_auto` |
| in `swap_candidates`, `if not n_pruned_total:` → `if True:` | `refine.py` | `test_nothing_to_swap_names_the_cause_that_applies` |
| in `apply_test_size`, `return dict(params or {})` (never inject the fraction) | `workflows.py` | `test_one_hold_out_fraction_reaches_every_split_that_can_use_it` |
| in `apply_test_size`, drop the `honours_test_size(...) is False` guard | `workflows.py` | `test_a_split_that_cannot_follow_the_fraction_is_not_given_one` |
| in `make_split`, delete the `honours_test_size` / `achieved_test_fraction` block | `workflows.py` | `test_every_split_records_the_fraction_it_actually_achieved` |
| in `clean_test_size`, drop the `MIN_TEST_SIZE <= v <= MAX_TEST_SIZE` check | `workflows.py` | `test_the_default_hold_out_is_eighty_twenty` |
| in `recipe_scales`, `return True` immediately | `workflows.py` | `test_a_model_that_needs_scaling_is_refused_an_unscaled_recipe` |
| drop `"needs_scaling": True` from `ridge` | `modeling.py` | `test_a_model_that_needs_scaling_is_refused_an_unscaled_recipe` |
| drop `"kind"` / `"supervised"` from `correlation_top_k` | `workflows.py` | `test_top_k_by_correlation_is_a_supervised_selector_not_preprocessing` |
| in `curve`, ignore the `include` argument | `prefilter.py` | `test_the_correlation_curve_can_be_asked_for_the_chosen_threshold_exactly` |
| in `prefilter_curve`, delete the `js_on_event("tap", ...)` callback | `interactive.py` | `test_the_correlation_curve_can_be_asked_for_the_chosen_threshold_exactly` |
| in `check_grouping`, set `shared = []` before returning | `workflows.py` | `test_every_split_verifies_grouping_rather_than_asserting_it`, `test_check_grouping_detects_a_ligand_on_both_sides` |
| in `merit`, `return np.abs(v) if ... else v` → `return v` | `cobra.py` | `test_the_best_ligands_are_the_most_selective_either_way`, `test_the_campaign_threshold_is_not_inverted_by_a_negative_best` |
| in `extrapolate`, `_by_ligand(n, groups)` → `_by_ligand(n, None)` | `cobra.py` | `test_cobra_extrapolation_holds_out_whole_ligands` |
| in `optimisation_cycles`, `_by_ligand(n, groups)` → `_by_ligand(n, None)` | `cobra.py` | `test_the_campaign_never_trains_on_a_replicate_of_a_ligand_it_scores` |
| in `pooled_r2`, `sst` over `y` instead of `yk` | `modeling.py` | `test_cv_r2_uses_one_row_set_for_both_sums` |
| in `cv_folds`, `k = min(n_folds, len(uniq))` → `k = n_folds` | `modeling.py` | `test_the_reported_fold_count_is_the_count_that_ran` |
| in `check_selector_grouping`, `return` before the row/ligand test | `pipeline.py` | `test_a_row_wise_press_criterion_is_refused_when_replicates_are_kept` |
| in `coverage_for`, `n_absent_cells = 0` | `features.py` | `test_missing_descriptor_percentages_count_absent_ligands_too` |
| in `build_matrix`, `elif drop_incomplete_columns:` → `elif False:` | `features.py` | `test_dropping_incomplete_descriptors_keeps_every_ligand` |
| in `build_matrix`, ignore `keep_columns` | `features.py` | `test_a_saved_model_is_predicted_with_the_columns_it_was_fitted_on` |
| drop `"drop_cols"` from the `build_feature_matrix` memo params | `pipeline.py` | `test_the_column_discard_is_part_of_the_cache_key` |
| in `assess`, `vifs = _vif(A)` → `vifs = [1.0 ...]` | `collinearity.py` | `test_collinearity_reports_a_high_vif_when_no_pair_is_correlated` |
| add `"loo"` to `AUTO_REQUESTS` | `modeling.py` | `test_an_explicit_leave_one_ligand_out_is_not_read_as_auto` |
| in `swap_candidates`, `if not n_pruned_total:` → `if True:` | `refine.py` | `test_nothing_to_swap_names_the_cause_that_applies` |
| in `apply_test_size`, `return dict(params or {})` (never inject the fraction) | `workflows.py` | `test_one_hold_out_fraction_reaches_every_split_that_can_use_it` |
| in `apply_test_size`, drop the `honours_test_size(...) is False` guard | `workflows.py` | `test_a_split_that_cannot_follow_the_fraction_is_not_given_one` |
| in `make_split`, delete the `honours_test_size` / `achieved_test_fraction` block | `workflows.py` | `test_every_split_records_the_fraction_it_actually_achieved` |
| in `clean_test_size`, drop the `MIN_TEST_SIZE <= v <= MAX_TEST_SIZE` check | `workflows.py` | `test_the_default_hold_out_is_eighty_twenty` |
| in `recipe_scales`, `return True` immediately | `workflows.py` | `test_a_model_that_needs_scaling_is_refused_an_unscaled_recipe` |
| drop `"needs_scaling": True` from `ridge` | `modeling.py` | `test_a_model_that_needs_scaling_is_refused_an_unscaled_recipe` |
| drop `"kind"` / `"supervised"` from `correlation_top_k` | `workflows.py` | `test_top_k_by_correlation_is_a_supervised_selector_not_preprocessing` |
| in `curve`, ignore the `include` argument | `prefilter.py` | `test_the_correlation_curve_can_be_asked_for_the_chosen_threshold_exactly` |
| in `prefilter_curve`, delete the `js_on_event("tap", ...)` callback | `interactive.py` | `test_the_correlation_curve_can_be_asked_for_the_chosen_threshold_exactly` |
| in `check_grouping`, set `shared = []` before returning | `workflows.py` | `test_every_split_verifies_grouping_rather_than_asserting_it`, `test_check_grouping_detects_a_ligand_on_both_sides` |
| in `merit`, `return np.abs(v) if ... else v` → `return v` | `cobra.py` | `test_the_best_ligands_are_the_most_selective_either_way`, `test_the_campaign_threshold_is_not_inverted_by_a_negative_best` |
| in `extrapolate`, `_by_ligand(n, groups)` → `_by_ligand(n, None)` | `cobra.py` | `test_cobra_extrapolation_holds_out_whole_ligands` |
| in `optimisation_cycles`, `_by_ligand(n, groups)` → `_by_ligand(n, None)` | `cobra.py` | `test_the_campaign_never_trains_on_a_replicate_of_a_ligand_it_scores` |
| in `pooled_r2`, `sst` over `y` instead of `yk` | `modeling.py` | `test_cv_r2_uses_one_row_set_for_both_sums` |
| in `cv_folds`, `k = min(n_folds, len(uniq))` → `k = n_folds` | `modeling.py` | `test_the_reported_fold_count_is_the_count_that_ran` |
| in `check_selector_grouping`, `return` before the row/ligand test | `pipeline.py` | `test_a_row_wise_press_criterion_is_refused_when_replicates_are_kept` |
| in `coverage_for`, `n_absent_cells = 0` | `features.py` | `test_missing_descriptor_percentages_count_absent_ligands_too` |
| in `build_matrix`, `elif drop_incomplete_columns:` → `elif False:` | `features.py` | `test_dropping_incomplete_descriptors_keeps_every_ligand` |
| in `build_matrix`, ignore `keep_columns` | `features.py` | `test_a_saved_model_is_predicted_with_the_columns_it_was_fitted_on` |
| drop `"drop_cols"` from the `build_feature_matrix` memo params | `pipeline.py` | `test_the_column_discard_is_part_of_the_cache_key` |
| in `assess`, `vifs = _vif(A)` → `vifs = [1.0 ...]` | `collinearity.py` | `test_collinearity_reports_a_high_vif_when_no_pair_is_correlated` |
| add `"loo"` to `AUTO_REQUESTS` | `modeling.py` | `test_an_explicit_leave_one_ligand_out_is_not_read_as_auto` |
| in `swap_candidates`, `if not n_pruned_total:` → `if True:` | `refine.py` | `test_nothing_to_swap_names_the_cause_that_applies` |
| in `apply_test_size`, `return dict(params or {})` (never inject the fraction) | `workflows.py` | `test_one_hold_out_fraction_reaches_every_split_that_can_use_it` |
| in `apply_test_size`, drop the `honours_test_size(...) is False` guard | `workflows.py` | `test_a_split_that_cannot_follow_the_fraction_is_not_given_one` |
| in `make_split`, delete the `honours_test_size` / `achieved_test_fraction` block | `workflows.py` | `test_every_split_records_the_fraction_it_actually_achieved` |
| in `clean_test_size`, drop the `MIN_TEST_SIZE <= v <= MAX_TEST_SIZE` check | `workflows.py` | `test_the_default_hold_out_is_eighty_twenty` |
| in `recipe_scales`, `return True` immediately | `workflows.py` | `test_a_model_that_needs_scaling_is_refused_an_unscaled_recipe` |
| drop `"needs_scaling": True` from `ridge` | `modeling.py` | `test_a_model_that_needs_scaling_is_refused_an_unscaled_recipe` |
| drop `"kind"` / `"supervised"` from `correlation_top_k` | `workflows.py` | `test_top_k_by_correlation_is_a_supervised_selector_not_preprocessing` |
| in `curve`, ignore the `include` argument | `prefilter.py` | `test_the_correlation_curve_can_be_asked_for_the_chosen_threshold_exactly` |
| in `prefilter_curve`, delete the `js_on_event("tap", ...)` callback | `interactive.py` | `test_the_correlation_curve_can_be_asked_for_the_chosen_threshold_exactly` |
| in `check_grouping`, set `shared = []` before returning | `workflows.py` | `test_every_split_verifies_grouping_rather_than_asserting_it`, `test_check_grouping_detects_a_ligand_on_both_sides` |
| in `merit`, `return np.abs(v) if ... else v` → `return v` | `cobra.py` | `test_the_best_ligands_are_the_most_selective_either_way`, `test_the_campaign_threshold_is_not_inverted_by_a_negative_best` |
| in `extrapolate`, `_by_ligand(n, groups)` → `_by_ligand(n, None)` | `cobra.py` | `test_cobra_extrapolation_holds_out_whole_ligands` |
| in `optimisation_cycles`, `_by_ligand(n, groups)` → `_by_ligand(n, None)` | `cobra.py` | `test_the_campaign_never_trains_on_a_replicate_of_a_ligand_it_scores` |
| in `pooled_r2`, `sst` over `y` instead of `yk` | `modeling.py` | `test_cv_r2_uses_one_row_set_for_both_sums` |
| in `cv_folds`, `k = min(n_folds, len(uniq))` → `k = n_folds` | `modeling.py` | `test_the_reported_fold_count_is_the_count_that_ran` |
| in `check_selector_grouping`, `return` before the row/ligand test | `pipeline.py` | `test_a_row_wise_press_criterion_is_refused_when_replicates_are_kept` |
| in `coverage_for`, `n_absent_cells = 0` | `features.py` | `test_missing_descriptor_percentages_count_absent_ligands_too` |
| in `build_matrix`, `elif drop_incomplete_columns:` → `elif False:` | `features.py` | `test_dropping_incomplete_descriptors_keeps_every_ligand` |
| in `build_matrix`, ignore `keep_columns` | `features.py` | `test_a_saved_model_is_predicted_with_the_columns_it_was_fitted_on` |
| drop `"drop_cols"` from the `build_feature_matrix` memo params | `pipeline.py` | `test_the_column_discard_is_part_of_the_cache_key` |
| in `assess`, `vifs = _vif(A)` → `vifs = [1.0 ...]` | `collinearity.py` | `test_collinearity_reports_a_high_vif_when_no_pair_is_correlated` |
| add `"loo"` to `AUTO_REQUESTS` | `modeling.py` | `test_an_explicit_leave_one_ligand_out_is_not_read_as_auto` |
| in `swap_candidates`, `if not n_pruned_total:` → `if True:` | `refine.py` | `test_nothing_to_swap_names_the_cause_that_applies` |
| in `validate_on_demand`, `built["Xp_aug"]` → `built["Xp"]` | `pipeline.py` | `test_the_permutation_test_searches_the_pool_the_run_searched` |
| in `rerank`, delete the `models.sort(...)` call | `pipeline.py` | `test_a_new_p_value_reranks_every_model` |
| in `assess`, `elif not tested_vs_chance:` → `elif False:` | `validity.py` | `test_an_empty_null_distribution_leaves_the_verdict_untested` |
| in `origin_key`, return `project_name` (or `session_id`) instead of the file hash | `catalogue.py` | `test_a_data_origin_is_the_file_not_the_project_name` |
| drop `file_sha256_16` from `list_sessions` | `sessions.py` | `test_a_data_origin_is_the_file_not_the_project_name` |
| in `models_for`, truncate `rows` to the first 20 | `catalogue.py` | `test_the_model_catalogue_is_exhaustive_and_says_when_outcomes_are_mixed` |
| in `bundle_from_run`, refit with a different seed or a scaled y | `store.py` | `test_screening_can_predict_from_an_unsaved_kept_model` |
| in `bySortKey`, make the null branch depend on `dir` | `app.jsx` | `test_a_null_sorts_last_in_both_directions` |
| in `prefilter_curve`, drop `renderers=` from the `HoverTool` | `interactive.py` | `test_the_curve_hover_only_attaches_to_sources_that_have_its_fields` |
| in `projection`, `meas_ok = np.ones(len(M), bool)` | `interactive.py` | `test_a_projection_leaves_out_the_molecules_it_cannot_place` |
| in `_solve_with_leverage`, drop the `sqrt(w)` row scaling | `sparse_mlr.py` | `test_weighted_press_equals_leave_one_molecule_out_refitting` |
| in the stepwise branch, `if groups is not None and ...` → `if False:` | `workflows.py` | `test_the_stepwise_selector_collapses_replicates_and_records_it` |
| in the stepwise branch, pass `X_validation`/`y_validation` to `search` | `workflows.py` | `test_the_selector_never_receives_hold_out_rows` |
| `samples_per_feature` back to `len(ytr) / len(cols)` | `modeling.py` | `test_samples_per_feature_counts_molecules_not_rows` |
| in `make_split`, drop the `test_size == 0` branch | `workflows.py` | `test_a_hundred_zero_hold_out_leaves_no_test_set` |
| in `clean_test_size`, remove the `v == 0` case | `workflows.py` | `test_the_default_hold_out_is_eighty_twenty` |
| in `hyperparameter_label`, `return ""` always | `catalogue.py` | `test_near_duplicate_models_are_distinguished_by_their_hyperparameters` |
| shorten `REPEAT_KEYS` to the visible columns | `catalogue.py` | `test_collapsing_repeats_groups_only_identical_configurations` |
| reintroduce a second copy of the verdict order in `rerank` | `pipeline.py` | `test_the_verdict_order_is_the_same_in_the_table_and_the_ranking` |
| reorder `VERDICT_ORDER` in `app.jsx` to put untested last | `app.jsx` | `test_the_verdict_order_is_the_same_in_the_table_and_the_ranking` |
| in `_fit_for_prediction`, `rows = tr` | `store.py` | `test_a_refit_on_all_rows_is_marked_and_its_equation_matches_its_estimator` |
| in `prefilter_curve`, drop `renderers=` from the `HoverTool` | `interactive.py` | `test_the_curve_hover_only_attaches_to_sources_that_have_its_fields` |
| in `projection`, `meas_ok = np.ones(len(M), bool)` | `interactive.py` | `test_a_projection_leaves_out_the_molecules_it_cannot_place` |
| in `_solve_with_leverage`, drop the `sqrt(w)` row scaling | `sparse_mlr.py` | `test_weighted_press_equals_leave_one_molecule_out_refitting` |
| in the stepwise branch, `if groups is not None and ...` → `if False:` | `workflows.py` | `test_the_stepwise_selector_collapses_replicates_and_records_it` |
| in the stepwise branch, pass `X_validation`/`y_validation` to `search` | `workflows.py` | `test_the_selector_never_receives_hold_out_rows` |
| `samples_per_feature` back to `len(ytr) / len(cols)` | `modeling.py` | `test_samples_per_feature_counts_molecules_not_rows` |
| in `make_split`, drop the `test_size == 0` branch | `workflows.py` | `test_a_hundred_zero_hold_out_leaves_no_test_set` |
| in `clean_test_size`, remove the `v == 0` case | `workflows.py` | `test_the_default_hold_out_is_eighty_twenty` |
| in `hyperparameter_label`, `return ""` always | `catalogue.py` | `test_near_duplicate_models_are_distinguished_by_their_hyperparameters` |
| shorten `REPEAT_KEYS` to the visible columns | `catalogue.py` | `test_collapsing_repeats_groups_only_identical_configurations` |
| reintroduce a second copy of the verdict order in `rerank` | `pipeline.py` | `test_the_verdict_order_is_the_same_in_the_table_and_the_ranking` |
| reorder `VERDICT_ORDER` in `app.jsx` to put untested last | `app.jsx` | `test_the_verdict_order_is_the_same_in_the_table_and_the_ranking` |
| in `_fit_for_prediction`, `rows = tr` | `store.py` | `test_a_refit_on_all_rows_is_marked_and_its_equation_matches_its_estimator` |
| in `prefilter_curve`, drop `renderers=` from the `HoverTool` | `interactive.py` | `test_the_curve_hover_only_attaches_to_sources_that_have_its_fields` |
| in `projection`, `meas_ok = np.ones(len(M), bool)` | `interactive.py` | `test_a_projection_leaves_out_the_molecules_it_cannot_place` |
| in `_solve_with_leverage`, drop the `sqrt(w)` row scaling | `sparse_mlr.py` | `test_weighted_press_equals_leave_one_molecule_out_refitting` |
| in the stepwise branch, `if groups is not None and ...` → `if False:` | `workflows.py` | `test_the_stepwise_selector_collapses_replicates_and_records_it` |
| in the stepwise branch, pass `X_validation`/`y_validation` to `search` | `workflows.py` | `test_the_selector_never_receives_hold_out_rows` |
| `samples_per_feature` back to `len(ytr) / len(cols)` | `modeling.py` | `test_samples_per_feature_counts_molecules_not_rows` |
| in `make_split`, drop the `test_size == 0` branch | `workflows.py` | `test_a_hundred_zero_hold_out_leaves_no_test_set` |
| in `clean_test_size`, remove the `v == 0` case | `workflows.py` | `test_the_default_hold_out_is_eighty_twenty` |
| in `hyperparameter_label`, `return ""` always | `catalogue.py` | `test_near_duplicate_models_are_distinguished_by_their_hyperparameters` |
| shorten `REPEAT_KEYS` to the visible columns | `catalogue.py` | `test_collapsing_repeats_groups_only_identical_configurations` |
| reintroduce a second copy of the verdict order in `rerank` | `pipeline.py` | `test_the_verdict_order_is_the_same_in_the_table_and_the_ranking` |
| reorder `VERDICT_ORDER` in `app.jsx` to put untested last | `app.jsx` | `test_the_verdict_order_is_the_same_in_the_table_and_the_ranking` |
| in `_fit_for_prediction`, `rows = tr` | `store.py` | `test_a_refit_on_all_rows_is_marked_and_its_equation_matches_its_estimator` |
| in `prefilter_curve`, drop `renderers=` from the `HoverTool` | `interactive.py` | `test_the_curve_hover_only_attaches_to_sources_that_have_its_fields` |
| in `projection`, `meas_ok = np.ones(len(M), bool)` | `interactive.py` | `test_a_projection_leaves_out_the_molecules_it_cannot_place` |
| in `_solve_with_leverage`, drop the `sqrt(w)` row scaling | `sparse_mlr.py` | `test_weighted_press_equals_leave_one_molecule_out_refitting` |
| in the stepwise branch, `if groups is not None and ...` → `if False:` | `workflows.py` | `test_the_stepwise_selector_collapses_replicates_and_records_it` |
| in the stepwise branch, pass `X_validation`/`y_validation` to `search` | `workflows.py` | `test_the_selector_never_receives_hold_out_rows` |
| `samples_per_feature` back to `len(ytr) / len(cols)` | `modeling.py` | `test_samples_per_feature_counts_molecules_not_rows` |
| in `make_split`, drop the `test_size == 0` branch | `workflows.py` | `test_a_hundred_zero_hold_out_leaves_no_test_set` |
| in `clean_test_size`, remove the `v == 0` case | `workflows.py` | `test_the_default_hold_out_is_eighty_twenty` |
| in `hyperparameter_label`, `return ""` always | `catalogue.py` | `test_near_duplicate_models_are_distinguished_by_their_hyperparameters` |
| shorten `REPEAT_KEYS` to the visible columns | `catalogue.py` | `test_collapsing_repeats_groups_only_identical_configurations` |
| reintroduce a second copy of the verdict order in `rerank` | `pipeline.py` | `test_the_verdict_order_is_the_same_in_the_table_and_the_ranking` |
| reorder `VERDICT_ORDER` in `app.jsx` to put untested last | `app.jsx` | `test_the_verdict_order_is_the_same_in_the_table_and_the_ranking` |
| in `_fit_for_prediction`, `rows = tr` | `store.py` | `test_a_refit_on_all_rows_is_marked_and_its_equation_matches_its_estimator` |
| in `curve`, `basis = df` (ignore `fit_rows`) | `prefilter.py` | `test_the_first_pass_is_estimated_on_molecules_not_rows` |
| in `one_row_per_molecule`, `return list(range(len(ligands)))` | `prefilter.py` | `test_the_first_pass_is_estimated_on_molecules_not_rows` |
| in `projection`, `merit = cand_val` (ignore the objective) | `interactive.py` | `test_the_candidate_cap_keeps_the_most_selective_not_the_most_positive` |
| in `split_composition`, drop `renderers=` from the `HoverTool` | `interactive.py` | `test_the_split_plot_names_the_molecules_and_hovers_only_on_points` |
| in `correlation_map`, delete the `fig.text(...)` glyph | `interactive.py` | `test_a_correlation_map_puts_the_number_in_the_cell` |
| in `projection`, `if len(cand_lig) > int(max_candidates):` → `if False:` | `interactive.py` | `test_the_screening_map_caps_candidates_and_reports_the_omission` |
| in `projection`, `if predictions and finite.size:` → `if finite.size:` | `interactive.py` | `test_the_screening_map_is_uncoloured_without_predictions` |
| in `kennard_stone_order`, `max(remaining, key=...)` → `min(...)` | `workflows.py` | `test_kennard_stone_spreads_the_training_set_and_interpolates_the_hold_out` |
| in the `kennard_stone` branch, walk `X` directly instead of `_standardised_by_molecule` | `workflows.py` | `test_kennard_stone_spreads_the_training_set_and_interpolates_the_hold_out` |
| in `_standardised_by_molecule`, `return np.nan_to_num(M), keys` before the divide | `workflows.py` | `test_kennard_stone_survives_a_degenerate_descriptor_matrix` |
| drop `test_size_note` from the `kennard_stone` registry entry | `workflows.py` | `test_every_split_records_the_fraction_it_actually_achieved` |
| in `kennard_stone_order`, `max(remaining, key=...)` → `min(...)` | `workflows.py` | `test_kennard_stone_spreads_the_training_set_and_interpolates_the_hold_out` |
| in the `kennard_stone` branch, walk `X` directly instead of `_standardised_by_molecule` | `workflows.py` | `test_kennard_stone_spreads_the_training_set_and_interpolates_the_hold_out` |
| in `_standardised_by_molecule`, `return np.nan_to_num(M), keys` before the divide | `workflows.py` | `test_kennard_stone_survives_a_degenerate_descriptor_matrix` |
| drop `test_size_note` from the `kennard_stone` registry entry | `workflows.py` | `test_every_split_records_the_fraction_it_actually_achieved` |
| in `build_clean_table`, `if "ee" in out.columns:` → `if False and ...` | `ingest.py` | `test_ddg_is_derived_from_ee_and_offered_as_an_outcome` |
| `MODELLABLE_OUTCOMES = OUTCOME_KINDS + DERIVED_OUTCOMES` → `= OUTCOME_KINDS` | `ingest.py` | `test_ddg_is_derived_from_ee_and_offered_as_an_outcome` |
| drop the `ddg` → `ddg_in_file` rename | `ingest.py` | `test_a_ddg_column_in_the_file_is_not_modelled` |
| in the stepwise branch, `criterion="press"` → `"validation"` | `workflows.py` | `test_stepwise_reports_the_ensemble_not_only_the_winner` |
| in `score_subset`, `q2 = _press_from(...)` → `q2 = r2(y_tr, fitted)` | `sparse_mlr.py` | `test_stepwise_stops_before_max_terms_when_press_does_not_improve` |
| in `_solve_with_leverage`, return `np.zeros(len(y))` for the leverage | `sparse_mlr.py` | `test_press_agrees_with_refitting_leave_one_out` |
| in `search`, `if backward:` → `if False:` | `sparse_mlr.py` | `test_the_backward_step_reaches_subsets_the_forward_path_cannot` |
| in `consider`, the `collinear(...)` guard → `if False:` | `sparse_mlr.py` | `test_stepwise_refuses_a_collinear_pair_inside_one_model` |
| in the stepwise branch, `record["prescreened_to"]` → `record["_prescreened_to"]` | `workflows.py` | `test_stepwise_prescreen_is_recorded_with_the_r_at_the_cut` |
| selector params `"n_candidates": 30` → `7` | `workflows.py` | `test_stepwise_reports_the_ensemble_not_only_the_winner` |
| in `battery`, `out["pcs_unavailable"] = unavailable` → `= {}` | `cobra.py` | `test_cobra_pcs_reports_all_twelve_metrics_or_says_why` |
| drop `"ran": True` from `bootstrap`'s return | `cobra.py` | `test_cobra_pcs_reports_all_twelve_metrics_or_says_why` |
| `"n_cobra": None` → `5` in `DEFAULT_SPEC` | `pipeline.py` | `test_cobra_runs_on_every_kept_model_by_default` |
| in `count_fits`, `cobra_per_model, n_cobra_models = 0, 0` | `runtime.py` | `test_runtime_estimate_counts_the_cobra_battery_and_the_selection` |
| in `selection_calls`, `perms = 0` | `runtime.py` | `test_runtime_estimate_counts_the_cobra_battery_and_the_selection` |
| in `cobra_axis_values`, error norm `1 - v/range` → `v/range` | `plots.py` | `test_the_cobra_radar_normalisation_points_outward_for_better` |
| in `clean_project_name`, `return text[:MAX]` → `return text` | `sessions.py` | `test_a_project_name_is_cleaned_but_never_used_as_an_identifier` |
| in `_labels_for`, `label = registry.get(k)...` → `label = k` | `pipeline.py` | `test_list_runs_reports_design_labels_not_registry_keys` |
| `ols` label → `"Linear regression (OLS)"` | `modeling.py` | `test_the_mvlr_model_is_named_for_what_it_is` |
| in `projection`, `if len(cand_lig) > int(max_candidates):` → `if False:` | `interactive.py` | `test_the_screening_map_caps_candidates_and_reports_the_omission` |
| in `projection`, `if predictions and finite.size:` → `if finite.size:` | `interactive.py` | `test_the_screening_map_is_uncoloured_without_predictions` |

`git checkout -- backend/` puts everything back.

Two of these matter more than the rest. The `Scaler` mutation is information
leakage — the classic way to publish an over-optimistic model. The `_rows_for`
mutation is R9, the ligand-level leak, which would inflate every test score in
the project without any visible symptom.

## 3. Feed it deliberately broken data

The point of the ingest checks is that bad data produces a *named refusal*, not
a plausible-looking number. Each of these should be caught, and you should be
able to tell which check caught it:

| Input | Expected |
|---|---|
| ee = `100` | refused, with an explanation about detection limits |
| ee = `>99` | censored; excluded by default, or used as `99` under the `limit` policy — never silently `99` |
| ee = `n.d.`, blank, `abc` | no value, row unusable, reason recorded |
| an (R,R)/(S,S) pair with both ee positive | **blocks**, and folding refuses |
| an (R,R)/(S,S) pair with opposite signs | folded, and reported as a new replicate |
| a ligand with no stereocentres in an ee dataset | flagged achiral |
| an atropisomeric biaryl | flagged *undecidable*, not quietly called achiral |
| a descriptor matrix with one `NaN` | handoff refuses, mentioning ROBERT's KNN imputer |
| ee column with 2 replicates only | no R²_max reported, and it says why |
| a ligand in two reactions, split by row | must be impossible — every split is grouped |

Notebook `02` sets several of these up for you.

## 3b. Attack the cross-validation directly

The reported CV R2 was 0.98 on 17 ligands and 512 descriptors, and that was worth
disbelieving. Reproduce the check:

```python
# selection inside the folds vs once on the whole training set, on pure noise
python -c "
import sys; sys.path.insert(0,'.')
import tests.test_layer as t; t.test_a_pure_noise_outcome_does_not_cross_validate_well()
print('nested CV does not find signal in noise')"
```

Then on your own data, compare the two figures every model card now shows:
`cross-validated R2 (nested)` against `CV R2 if selection sat outside`. The second
is what this app used to report and what most published CV numbers are. If the gap
is large, the descriptor pool is doing the work.

Three things that are still *not* protected by nesting, and cannot be:

| | why |
|---|---|
| the leaderboard maximum | 500+ candidates are ranked by the same CV R2 they report, so the winner is the maximum of many noisy estimates |
| `refinement.cv_r2_after` | the swap search optimises CV R2 from outside the loop |
| the descriptor pool itself | 512 descriptors for 17 ligands is a large search space however honestly you score it |

Judge a model on the hold-out and the y-randomisation p-value, not on CV R2.

## 4. What is *not* covered

Being explicit, because a passing suite invites the wrong conclusion.

- **The science.** Almost nothing here has touched real BUNNY data. The three
  libraries load and verify, and `thermo.py` is now checked against the paper's
  own `ddg` column over 23 real Case Study I rows — which is what revealed that
  the paper truncated R to 0.001987 while we use the SI-exact value, a 1.03e-4
  relative offset that M1c must allow for. No model has been fitted to real data.
- **`stereo.py` against real RDKit — now covered, and it was worth doing.** The
  first run on RDKit 2026.03.5 found two bugs: `analyse` keyed rows on the SMILES
  as typed while `mirror_smiles` returns a canonical one (so *no* enantiomer pair
  was ever detected, and a same-sign pair folded silently), and the biaryl SMARTS
  matched every biaryl bond (so plain bipyridine abstained instead of being
  called achiral). Both fixed, both with regression tests on the real path, both
  confirmed to fail on reversion. The four original pair tests inject fake mirror
  functions over already-consistent labels, which is precisely why they could not
  see the first bug — a caution worth generalising to the rest of the suite.
- **`robert_io.run()`**. The handoff files are tested; the invocation is not.
  ROBERT has never been run from here, and is not installed in the venv.
- **The older engine** (`modeling.py`, `workflows.py`, `validity.py`,
  `plots.py`, `main.py`). Verified only by adversarial review with a stubbed
  scikit-learn, and scheduled for deletion during M1.
- **The null test.** Partly implemented now.
  `test_a_pure_noise_outcome_does_not_cross_validate_well` builds an outcome with
  nothing in it and confirms the nested protocol scores it below zero, where the
  old selection-outside protocol scored it at +0.5. The app's y-randomisation test
  redoes selection on every permutation and now uses the same grouped folds, so
  its p-value is like-for-like. Still missing (M2) is the **end-to-end** version:
  shuffle the outcome, run the whole search *including refinement*, and confirm
  no model is labelled `pass` over ≥20 shuffles. Refinement is the stage that
  could still manufacture a passing model, because it optimises the very score it
  reports — see `refinement.cv_r2_after_is_an_optimum`.
- **Baseline comparison is not yet wired into the pipeline.** `baselines.py`
  works standalone; nothing calls it automatically yet.

## 5. Reading the code in a useful order

Smallest and most checkable first:

1. `backend/thermo.py` — pure functions, one formula, constants you can verify
   against Table S15 with a calculator.
2. `backend/replicates.py` — textbook statistics; check the pooled-variance
   formula and the χ² interval against any reference.
3. `backend/names.py` — string handling, no maths.
4. `backend/splits.py` — read `_fold` and satisfy yourself the assertion cannot
   be bypassed.
5. `backend/stereo.py` — the decision table in `analyse`. Ask whether the four
   outcomes are the right four.
6. `backend/sparse_mlr.py` — the part I would most expect to differ from your
   published protocol. Compare against
   `SigmanGroup/BNNY/modeling/linear_modeling_oos_validations_cs1.ipynb`.
7. `backend/robert_io.py` — read the three numbered points in the docstring and
   check them against ROBERT's own source.

## 6. Where I would look for my own mistakes

Being specific rather than modest:

- **`sparse_mlr.search`** — the stepwise growth is fiddlier than the rest, and
  the `frontier` bookkeeping is the code I am least confident in. The exhaustive
  path (subsets up to 2 terms) is solid; the stepwise extension to 3 is where I
  would look first.
- **The gap penalty weight.** Default 0.5, invented by me. On synthetic data it
  demoted a correct model from rank 1 to rank 11. Your SI describes the penalty
  but not its weight — this needs calibrating against CS I.
- **`names.axes` site matching** takes the *first* site token it finds, so a name
  mentioning two sites (`Sterimol_B5_N2_Ni`) is assigned one of them. That is
  fine for grouping but may not be what you would call the site.
- **`kennard_stone`** averages descriptors per ligand before selecting, which is
  a reasonable but arbitrary choice for pooled reactions.
- **`thermo.parse_ee`** accepts a comma decimal separator, which means `1,5`
  becomes `1.5` rather than being rejected. Deliberate, but if your data ever
  contains thousands separators it will silently mangle them.

## 7. Ligand identity — the single point of failure

Every ligand is keyed on its RDKit canonical SMILES. Descriptor lookup,
coverage, replicate grouping, split grouping and enantiomer detection all depend
on that one key, so it is worth attacking directly:

```python
from backend import chem
chem.canonical_smiles("c1ccncc1") == chem.canonical_smiles("C1=CC=CN=C1")   # same pyridine
chem.canonical_smiles("C[C@H](N)C(=O)O") != chem.canonical_smiles("C[C@@H](N)C(=O)O")  # stereo kept
chem.fingerprint()          # which RDKit produced the keys
```

Take a dozen ligands from your screening set, write each one two different ways
by hand, and confirm the keys agree. Then check the reverse: a pair you know to
be different must not collide.

**What canonicalisation deliberately does not unify: enantiomers.** (R,R) and
(S,S) must stay distinct, because the sign of ee depends on which one was used.
But BUNNY stores only one of them, so `FeatureSet.resolve` falls back to the
mirror image for *descriptor lookup* — exact for reflection-invariant
descriptors, and the 48 octant/quadrant ones are withheld rather than guessed.
Attack this directly: confirm that a mirror-resolved ligand's Sterimol and %Vbur
totals match its enantiomer's exactly, and that every octant column is blank.

**What canonicalisation does not unify:** tautomers, protonation state, and
salts. A ligand recorded as its hydrochloride will not match the free base in
BUNNY, and coverage will simply call it absent. `chem.fragment_report(smiles)`
finds those, and `chem.largest_fragment` strips counterions — deliberately not
automatic, since removing a fragment changes what the row means.

Mutations for §2's table:

| Change | File | Test that must fail |
|---|---|---|
| in `canonical_smiles`, `return s` instead of the RDKit round trip | `chem.py` | `test_no_silent_text_matching` |
| in `canonical_smiles`, add `isomericSmiles=False` to `MolToSmiles` | `chem.py` | `test_canonicalisation_keeps_stereochemistry` |
| delete the `require_matching` call in `build_matrix` | `features.py` | `test_identity_critical_paths_refuse_without_rdkit` |
| drop `chem.fingerprint()` from `cache_key` | `cache.py` | `test_cache_key_tracks_the_rdkit_version` |
