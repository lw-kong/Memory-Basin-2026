
%% setting environment
if ispc
    addpath '..'
    addpath '..\..'
    addpath 'D:\Research\Reservoir\Basin2026\Tool_classifier'
    addpath 'D:\Research\Reservoir\Basin2026\Tool_trainedRCs'
else
    addpath '..'
    addpath '../..'
    addpath '/home/lk563/Reservoir/Basin2026/Tool_classifier'
    addpath '/home/lk563/Reservoir/Basin2026/Tool_trainedRCs'
    %parpool('local',52)
    par_num = 20;
    parpool('local',par_num)
end

rng((now*1000-floor(now*1000))*100000)

filename_body = 'save_P6a_627_body1_p0_0.mat';
load(filename_body)
filename_save = ['save_basin_P6a_627_body1_' datestr(now,30) '_' num2str(randi(999)) '.mat'];
load('save_classifier_P6a_0.mat')

%load(filename_load)
clear x_validate x_real t_validate train_data plot_dim bo_i
dim = 3;

%%
rng(12)
r_origin_point = r_hidden(25,:)';
%
v1 = randn(n,1);
v1 = v1/norm(v1);
v2 = randn(n,1);
v2 = v2/norm(v2);
v2 = v2 - (v1'*v2)*v1;
v2 = v2/norm(v2);


para_set1 = -1:0.005:1;
para_set2 = -1:0.005:1;


% 1.5*sqrt(4000)/sqrt(2400) = 1.94
% 1.5*sqrt(1000)/sqrt(2400) = 0.97

%predict_r_step_cut = 50 + 100;  % v4
%predict_r_step_length = 360; % v4
predict_r_step_cut = 400;
predict_r_step_length = 200;
%% classifer settings
tp_output = 6;

start_len_cut =  0;                 % shorter
test_r_step_cut = 25;
test_r_step_length = 150;

test_data_length = test_r_step_cut + test_r_step_length;
flag_classifer_test = [classifier_n classifier_a test_r_step_length test_r_step_cut 1 dim];

%% main
tic
classifier_test_result = zeros(length(para_set1),length(para_set2));
for para1_i = 1:length(para_set1)
    para1 = para_set1(para1_i);
    temp_classifier_test_result = zeros(length(para_set2),1);
    parfor para2_i = 1:length(para_set2)
        para2 = para_set2(para2_i);

        r_init = r_origin_point + para1 * v1 + para2 * v2;
        flag_r = [n dim a 1 predict_r_step_cut predict_r_step_length];
        predict_r = func_STP_predict_basin0(r_init,0,W_in,W_r,W_out,flag_r);

        % classifier
        test_input = predict_r;
        test_input = test_input(start_len_cut+1:start_len_cut+test_data_length,:);  % gen 7
        [~,test_output] = func_test_classifier_onetrial(...
            test_input(1:test_data_length,:),...
            classifier_W_in,classifier_W_r,classifier_W_out,flag_classifer_test); % gen 7

        s2_result = func_s2(test_output);
        
        temp_classifier_test_result(para2_i) = s2_result;
    end
    classifier_test_result(para1_i,:) = temp_classifier_test_result;
    save(filename_save,'para_set1','para_set2','classifier_test_result')
    fprintf('%f is done\n', para1_i/length(para_set1) )
    toc
end


clear data_all r_hidden
save(filename_save)
