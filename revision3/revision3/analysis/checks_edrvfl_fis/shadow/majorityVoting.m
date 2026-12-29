function EVAL = majorityVoting(Y, pred_idx)  % Records the class chosen by every layer.
global VOTES
VOTES{end+1} = pred_idx; EVAL = 0;
end
