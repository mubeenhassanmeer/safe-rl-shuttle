|                                                |   success |   episodes_with_slip |   mean_slip_steps |   overshoot_mm |   final_err_mm |   t_arrive_s |   interventions |
|:-----------------------------------------------|----------:|---------------------:|------------------:|---------------:|---------------:|-------------:|----------------:|
| ('random', 'MPC-nominal')                      |         1 |                0.487 |            20.16  |         60.014 |          0.008 |        4.118 |           0     |
| ('low-mu 0.15', 'MPC-nominal')                 |         1 |                1     |            73.707 |        297.575 |          0.142 |        5.888 |           0     |
| ('random', 'MPC-robust')                       |         1 |                0     |             0     |          0.097 |          0     |        3.897 |           0     |
| ('low-mu 0.15', 'MPC-robust')                  |         1 |                0     |             0     |          0.097 |          0     |        3.897 |           0     |
| ('random', 'MPC-oracle (knows mu)')            |         1 |                0     |             0     |          0.003 |          0     |        3.745 |           0     |
| ('low-mu 0.15', 'MPC-oracle (knows mu)')       |         1 |                0     |             0     |          0.104 |          0     |        3.881 |           0     |
| ('random', 'PPO')                              |         1 |                0.167 |             0.943 |         10.968 |          4.617 |        4.073 |           0     |
| ('low-mu 0.15', 'PPO')                         |         1 |                1     |            14.243 |          8.571 |          4.619 |        4.373 |           0     |
| ('random', 'PPO+filter (deploy only)')         |         1 |                0     |             0     |          0.102 |          0.006 |        4.022 |         120.987 |
| ('low-mu 0.15', 'PPO+filter (deploy only)')    |         1 |                0     |             0     |          0.102 |          0.006 |        4.022 |         120.987 |
| ('random', 'PPO shielded-trained+filter')      |         1 |                0     |             0     |          0.097 |          0.012 |        3.262 |         200     |
| ('low-mu 0.15', 'PPO shielded-trained+filter') |         1 |                0     |             0     |          0.097 |          0.012 |        3.262 |         200     |
| ('random', 'MPC-nominal+filter')               |         1 |                0     |             0     |          0     |          0.001 |        4.043 |          50.207 |
| ('low-mu 0.15', 'MPC-nominal+filter')          |         1 |                0     |             0     |          0     |          0.001 |        4.043 |          50.207 |