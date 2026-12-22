| controller                  |   success |   episodes_with_slip |   mean_slip_steps |   overshoot_mm |   final_err_mm |   t_arrive_s |
|:----------------------------|----------:|---------------------:|------------------:|---------------:|---------------:|-------------:|
| MPC-nominal                 |         1 |                0.381 |            24.238 |        104.566 |          0.03  |        4.106 |
| MPC-robust                  |         1 |                0.016 |             0.19  |          0     |          0     |        3.974 |
| PPO                         |         1 |                0.222 |             1.571 |         10.491 |          4.617 |        4.079 |
| PPO+filter (deploy only)    |         1 |                0     |             0     |          0.104 |          0.005 |        4.076 |
| PPO shielded-trained+filter |         1 |                0     |             0     |          0.101 |          0.011 |        3.329 |
| MPC-nominal+filter          |         1 |                0.016 |             0.079 |          0     |          0.001 |        4.11  |