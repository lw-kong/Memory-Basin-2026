
addpath 'D:\Research\Reservoir\MultiMemory_InitHideenState\Wave-3-2022.5\Data_more\rand_smooth'

repeat_run_num = 2;

load('s0_1000_t2e4_0.mat')

rng('shuffle')
tic

n = 2000;
for repeat_run_i = 1:repeat_run_num
    filename_save = ['save_P6a_N' num2str(n) '_' datestr(now,30) '_' num2str(randi(999)) '.mat'];
    load('s0_1000_t2e4_0.mat')
    func_run_S6_STP_train
    clear data_all train_data
    save(filename_save)
end