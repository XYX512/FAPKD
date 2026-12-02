%% Initialize the environment
clc;
clear;

%% Create the output directory
folderPath = fullfile(fileparts(mfilename('fullpath')), 'Datasets', 'ngsim_processed');
if ~isfolder(folderPath)
    mkdir(folderPath);
end

%% Load the data
us101_1 = 'raw_data/trajectories-0750am-0805am.txt';
us101_2 = 'raw_data/trajectories-0805am-0820am.txt';
us101_3 = 'raw_data/trajectories-0820am-0835am.txt';
i80_1 = 'raw_data/trajectories-0400-0415.txt';
i80_2 = 'raw_data/trajectories-0500-0515.txt';
i80_3 = 'raw_data/trajectories-0515-0530.txt';
traj{1} = load(us101_1);
traj{1} = single([ones(size(traj{1},1),1),traj{1}]);
traj{2} = load(us101_2);
traj{2} = single([2*ones(size(traj{2},1),1),traj{2}]);
traj{3} = load(us101_3);
traj{3} = single([3*ones(size(traj{3},1),1),traj{3}]);
traj{4} = load(i80_1);
traj{4} = single([4*ones(size(traj{4},1),1),traj{4}]);
traj{5} = load(i80_2);
traj{5} = single([5*ones(size(traj{5},1),1),traj{5}]);
traj{6} = load(i80_3);
traj{6} = single([6*ones(size(traj{6},1),1),traj{6}]);

%% Select and preprocess the input columns
% traj columns: scene ID, vehicle ID, frame ID, X, Y, size, class, speed, acceleration, lane, and gap
for i = 1:6
    traj{i} = traj{i}(:,[1,2,3,6,7,10,11,12,13,14,15,18]);
    % Compute vehicle size as length times width
    traj{i}(:,6) = traj{i}(:,6) .* traj{i}(:,7);
    traj{i}(:,7) = [];
    if i <= 3
        traj{i}(traj{i}(:,8)>=6,8) = 6;  
    end
end

%% Build the dataset representation
vehTrajs{1} = containers.Map;
vehTrajs{2} = containers.Map;
vehTrajs{3} = containers.Map;
vehTrajs{4} = containers.Map;
vehTrajs{5} = containers.Map;
vehTrajs{6} = containers.Map;
vehTimes{1} = containers.Map;
vehTimes{2} = containers.Map;
vehTimes{3} = containers.Map;
vehTimes{4} = containers.Map;
vehTimes{5} = containers.Map;
vehTimes{6} = containers.Map;
for i = 1:6
    % Group trajectory rows by vehicle ID in vehTrajs
    vehIds = unique(traj{i}(:,2));
    for j = 1:length(vehIds)
        vehTrajs{i}(int2str(vehIds(j))) = traj{i}(traj{i}(:,2) == vehIds(j),:);
    end
    % Group trajectory rows by frame ID in vehTimes
    timeFrames = unique(traj{i}(:,3));
    for j = 1:length(timeFrames)
        vehTimes{i}(int2str(timeFrames(j))) = traj{i}(traj{i}(:,3) == timeFrames(j),:);
    end
    for j = 1:length(traj{i}(:,1))  
        dsId = traj{i}(j,1);
        vehId = traj{i}(j,2);
        time = traj{i}(j,3);
        vehtraj = vehTrajs{i}(int2str(vehId));
        ind = find(vehtraj(:,3)==time);
        ind = ind(1);
        lane = traj{i}(j,10);
        % Lateral maneuver:
        ub = min(size(vehtraj,1),ind+40);
        lb = max(1, ind-40);
        if vehtraj(ub,10)>vehtraj(ind,10) || vehtraj(ind,10)>vehtraj(lb,10)
            traj{i}(j,12) = 3;
        elseif vehtraj(ub,10)<vehtraj(ind,10) || vehtraj(ind,10)<vehtraj(lb,10)
            traj{i}(j,12) = 2;
        else
            traj{i}(j,12) = 1;
        end
        % Longitudinal maneuver:
        ub = min(size(vehtraj,1),ind+50);
        lb = max(1, ind-30);
        if ub == ind || lb == ind
            traj{i}(j,13) = 1;
        else
            vHist = (vehtraj(ind,5)-vehtraj(lb,5))/(ind-lb);
            vFut = (vehtraj(ub,5)-vehtraj(ind,5))/(ub-ind);
            if vFut/vHist <0.8
                traj{i}(j,13) =2;
            elseif vFut/vHist > 1.25
                traj{i}(j,13) = 3;
            else
                traj{i}(j,13) =1;
            end
        end
        % Populate the 13-by-3 neighbor grid:
        t = vehTimes{i}(int2str(time));
        frameEgo = t(t(:,10) == lane,:);
        frameL = t(t(:,10) == lane-1,:);
        frameR = t(t(:,10) == lane+1,:);
        if ~isempty(frameL)
            for k = 1:size(frameL,1)
                y = frameL(k,5)-traj{i}(j,5);
                if abs(y) <90
                    gridInd = 1+round((y+90)/15);
                    traj{i}(j,13+gridInd) = frameL(k,2);
                end
            end
        end
        for k = 1:size(frameEgo,1)
            y = frameEgo(k,5)-traj{i}(j,5);
            if abs(y) <90 && y~=0
                gridInd = 14+round((y+90)/15);
                traj{i}(j,13+gridInd) = frameEgo(k,2);
            end
        end
        if ~isempty(frameR)
            for k = 1:size(frameR,1)
                y = frameR(k,5)-traj{i}(j,5);
                if abs(y) <90
                    gridInd = 27+round((y+90)/15);
                    traj{i}(j,13+gridInd) = frameR(k,2);
                end
            end
        end     
    end
end
clearvars -except traj folderPath
save(fullfile(folderPath, 'alltraj'),'traj');

%% Split the dataset
% Build tracks and trajAll
tracks = {};
trajAll = [];
for i = 1:6
    vehIds = unique(traj{i}(:, 2));
    for j = 1:length(vehIds)
        vehTrack = traj{i}(traj{i}(:, 2)==vehIds(j), :);
        tracks{i,vehIds(j)} = vehTrack(:, 3:11)';
        filtered = vehTrack(30+1:end-50, :);
        trajAll = [trajAll; filtered];
    end
end
trajAll = trajAll(:,[1,2,3,12:end]);
save(fullfile(folderPath, 'fulldataset'),'trajAll','tracks');
% Split the data into training, validation, and test sets in a 7:1:2 ratio
clear traj;
trajTr=[];
trajVal=[];
trajTs=[];
for i = 1:6
    no = trajAll(trajAll(:,1)==i,:);
    N = size(no, 1);
    idx1 = floor(N * 0.7);      % End of the training set (70%)
    idx2 = floor(N * 0.8);      % End of the validation set (80%)
    % Assign rows to non-overlapping splits
    trajTr  = [trajTr;  no(1:idx1, :)];          % Training set: 1 through idx1
    trajVal = [trajVal; no(idx1+1:idx2, :)];     % Validation set: idx1 + 1 through idx2
    trajTs  = [trajTs;  no(idx2+1:end, :)];      % Test set: idx2 + 1 through the end
end

%% Save the dataset
traj = trajTr;
save(fullfile(folderPath, 'TrainSet'),'traj','tracks');
traj = trajVal;
save(fullfile(folderPath, 'ValSet'),'traj','tracks');
traj = trajTs;
save(fullfile(folderPath, 'TestSet'),'traj','tracks');