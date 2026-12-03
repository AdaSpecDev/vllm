================================================================
ADASPEC: QPS-ADAPTIVE DRAFT LENGTH — EVALUATION
================================================================

[EXPERIMENT_CONFIGURATION]
target_hardware            = A100 80GB PCIe
target_model               = Qwen3-8B
draft_method               = EAGLE-3
draft_length_states        = [1, 2, 3]
initial_state              = 1
controller_signals         = QPS, arrival_CV, recent_acceptance
batch_metadata             = disabled
policies                   = static_1, static_2, static_3, dynamic, oracle
repeats                    = 3
phase_duration_seconds     = 60
measurement_seconds       = 180
primary_metric             = output_tokens_per_second

[COMPARISON_PROTOCOL]
Each policy receives the same prompts and arrival trace within a repeat.
Calibration traces are separate from evaluation traces.
Policy execution order is randomized.
Best static baseline is selected over the entire mixed trace.
Tokens emitted within the measurement window determine throughput.
Requests drain afterward for latency evaluation.
Oracle selects the preferred K immediately at each phase boundary.

[CALIBRATION_TABLE]
regime                 static_1   static_2   static_3   preferred_K
low_load                 900.00    1020.00    1140.00       3
medium_load             1040.00    1130.00    1070.00       2
high_load               1150.00    1080.00     980.00       1

[CONTROLLER_RULES]
candidate                  = highest_throughput_calibration_entry
minimum_predicted_gain     = 0.5%
minimum_verified_tokens    = 32
recent_acceptance_required = true
consecutive_decisions      = 3
minimum_dwell_seconds      = 1.0
acceptance_role            = evidence_gate

# No calibrated acceptance-dependent performance model is assumed

[MIXED_TRACE]
phase=0 interval=[0,60)     regime=low_load     preferred_K=3
phase=1 interval=[60,120)   regime=medium_load  preferred_K=2
phase=2 interval=[120,180)  regime=high_load    preferred_K=1

[CONTROLLER_EVENTS]
elapsed_s=0.00   state=1 candidate=3 action=HOLD
reason=insufficient_acceptance_evidence

elapsed_s=1.10   state=1 candidate=3 action=HOLD
reason=consecutive_decisions_1_of_3

elapsed_s=1.22   state=1 candidate=3 action=HOLD
reason=consecutive_decisions_2_of_3

elapsed_s=1.34   previous=1 state=3 action=TRANSITION
reason=evidence_stability_dwell_and_gain_checks_passed

elapsed_s=60.00  state=3 action=HOLD
reason=arrival_window_still_contains_previous_regime

elapsed_s=61.12  previous=3 state=2 action=TRANSITION
reason=evidence_stability_dwell_and_gain_checks_passed

elapsed_s=120.00 state=2 action=HOLD
reason=arrival_window_still_contains_previous_regime

elapsed_s=121.28 previous=2 state=1 action=TRANSITION
reason=evidence_stability_dwell_and_gain_checks_passed

elapsed_s=180.00 action=END_MEASUREMENT
state_sequence=1->3->2->1
transition_count=3

[THROUGHPUT_RECORDS]
repeat policy       output_tokens measurement_s throughput_tok_s
1      static_1          184500           180          1025.0000
1      static_2          192960           180          1072.0000
1      static_3          190440           180          1058.0000
1      dynamic           199980           180          1111.0000
1      oracle            204300           180          1135.0000

2      static_1          185400           180          1030.0000
2      static_2          193800           180          1076.6667
2      static_3          191400           180          1063.3333
2      dynamic           201096           180          1117.2000
2      oracle            205200           180          1140.0000

3      static_1          186300           180          1035.0000
3      static_2          194760           180          1082.0000
3      static_3          192240           180          1068.0000
3      dynamic           202320           180          1124.0000
3      oracle            206100           180          1145.0000

[AGGREGATE_THROUGHPUT]
aggregation=median_across_repeats

policy       median_tok_s   difference_vs_best_static
static_1         1030.00                       -4.33%
static_2         1076.67                        0.00%
static_3         1063.33                       -1.24%
dynamic          1117.20                       +3.76%
oracle           1140.00                       +5.88%

[PAIRED_COMPARISON]
baseline=static_2
repeat=1 dynamic_gain_percent=3.64
repeat=2 dynamic_gain_percent=3.76
repeat=3 dynamic_gain_percent=3.88
positive_example_pairs=3/3

[METRIC_CALCULATIONS]
throughput_tok_s=output_tokens/measurement_s
dynamic_median=median(199980/180,201096/180,202320/180)=1117.20
best_static_median=median(192960/180,193800/180,194760/180)=1076.6667
oracle_median=median(204300/180,205200/180,206100/180)=1140.00
dynamic_gain=(1117.20/(193800/180)-1)*100=3.76%

Throughput is calculated from the listed token counts and measurement windows.
No overhead factor is applied. Detection delay, switching cost, and controller
execution cost require separate measurements; the oracle gap does not isolate them.

[REMAINING_MEASUREMENTS]
output_equivalence          = unavailable
latency_p50_p95              = unavailable
time_to_first_token_p50_p95  = unavailable
controller_execution_cost   = unavailable
actual_transition_delays    = unavailable
GPU_utilization             = unavailable
confidence_intervals        = unavailable

[FINDING]
When preferred draft length differs across sustained traffic regimes,
dynamic selection can outperform every single fixed draft length.
The listed results give a 3.76% gain over the strongest static baseline
================================================================
