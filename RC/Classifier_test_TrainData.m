% chose one of the best bo training results
% different tp_set and ode_parameter_set
% warm up
% no return map validation
% control parameter is 1 dim


% use save_train_S0_6_0.mat   instead of  save_classifier_S0_6_0.mat


%addpath('\klw\Research\Functions');
%addpath('\klw\Research\Reservoir\PredictBehaviorUnderDiffPara\STP_reorganize_phase');
addpath 'D:\Research\Reservoir\MultiMemory_InitHideenState\Wave-3-2022.5\Data_more\rand_smooth'

dim = 3;
n = classifier_n;
a = classifier_a;
W_in = classifier_W_in;
res_net = classifier_W_r;
P = classifier_W_out;

tp_output = 16;


test_r_step_cut = 100;
test_r_step_length = 500;

%{
load('data_S6_1.mat')
start_len_cut = 2e4;
rand_start_len = 1.5e4;
tp_test = 6;
train_repeat_num = 5;
tp_test_set = repmat(1:tp_test,[1,train_repeat_num]);
%}

%{
load('data_S16_1.mat')
start_len_cut = 2e4;
rand_start_len = 1.5e4;
tp_test = 16;
train_repeat_num = 5;
tp_test_set = repmat(1:tp_test,[1,train_repeat_num]);
%}

%
load('s0_1000_t2e4_0.mat')
start_len_cut = 10;
rand_start_len = 1e3;
tp_test = 6;
test_repeat_num = 8;
tp_test_set = repmat(1:tp_test,[1,test_repeat_num]);
%

rng('shuffle');
tic;

%% preparing training data
test_data_length = test_r_step_cut + test_r_step_length + 10;
test_input = zeros(length(tp_test_set), test_data_length,dim); % data that goes into reservior_training

for trial_i = 1:length(tp_test_set)
    tp = tp_test_set(trial_i);

    start_step_i = start_len_cut + randi(rand_start_len);
    test_input(trial_i,:,1:dim) = data_all(tp,...
        start_step_i:start_step_i-1+test_data_length,:);   % not overlap with training

end


%% test

fprintf('testing...\n');
flag_r_train = [n a test_r_step_length test_r_step_cut 1 dim];
[t_validate,x_validate] = func_test_classifier(test_input,W_in,res_net,P,flag_r_train);
toc

%% plot
figure('Name','Reservoir Predict')
set(gcf,'color','white')
for trial_i = 1:length(tp_test_set)
    subplot(test_repeat_num,tp_test,trial_i)
    plot_temp = reshape(x_validate(trial_i,:,:),size(x_validate,2),size(x_validate,3));
    imagesc(plot_temp')
    clim([0,1])
    xlabel('steps');
    ylabel('index of attractors');
    %title(['Validate with No.' num2str( tp_train_set(trial_i) )])

    %{
    score_temp = mean(plot_temp);
    score_temp = exp(10*score_temp);
    score_temp = score_temp/sum(score_temp);
    title(['score: ' num2str( max(score_temp) )])
    %}

    s2 = mean(plot_temp);
    [s2_max,s2_max_indx] = max(s2); 
    s2(s2_max_indx) = 0;

    if abs(s2_max-1) < 0.3 && max(abs(s2)) < 0.3
        title(['is No.' num2str( s2_max_indx )])
    else
        title('failed','Color','red')
    end
    box on
end