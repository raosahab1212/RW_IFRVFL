% Runs edRVFL_FIS_train.m and edRVFL_FIS_test.m of the original authors, unchanged, on the cases in io/.
% Set EDRVFL_FIS to a copy of https://github.com/mtanveer1/edRVFL-FIS first.
warning('off', 'all');
addpath(getenv('EDRVFL_FIS')); addpath([pwd '/shadow'], '-begin');
global Q CENTER VOTES
files = glob('io/in_*.mat');
for k = 1:numel(files)
    d = load(files{k});
    Q = {}; VOTES = {}; CENTER = d.center;
    for i = 1:d.L, Q{end+1} = (d.(sprintf('w%d', i))+1)/2; Q{end+1} = d.(sprintf('b%d', i)); end
    o = struct('N', d.N, 'L', d.L, 'C', d.C, 'activation', d.act, 'scale', 1, 'renormal', 1, 'normal_type', d.nt, 'NumFuzzyRule', d.R, 'clus', d.clus);
    o.Alpha = d.Alpha;
    model = edRVFL_FIS_train(d.X, d.Y, o);
    edRVFL_FIS_test(d.T, d.YT, model, o);
    out = struct('train_votes', VOTES{1}, 'test_votes', VOTES{2});
    for i = 1:d.L
        out.(sprintf('beta%d', i)) = model.beta{i}; out.(sprintf('mu%d', i)) = model.mu{i}; out.(sprintf('sigma%d', i)) = model.sigma{i};
    end
    save('-v7', strrep(files{k}, 'in_', 'out_'), '-struct', 'out');
end
disp(numel(files));
