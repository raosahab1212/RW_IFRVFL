function r = rand(varargin)  % Hands out the matrices saved from Python, in the order the authors' code asks for them.
global Q
r = Q{1}; Q(1) = [];
assert(isequal(size(r), [varargin{1} varargin{2}]));
end
