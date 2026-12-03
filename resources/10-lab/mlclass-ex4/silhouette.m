function [best_size, sil_scores, accs] = ex4_silhouette_search(max_size, n_sample)
% Для каждого числа нейронов в скрытом слое (1..max_size) обучает сеть,
% считает средний коэффициент силуэта по активациям скрытого слоя
% (кластеры = истинные метки цифр) и строит график.
%
% Вход:
%   max_size  - максимальное число нейронов (по умолчанию 50)
%   n_sample  - размер подвыборки для расчёта силуэта (по умолчанию 1000,
%               полный расчёт на 5000 точках занимает слишком много памяти/времени)
%
% Выход:
%   best_size   - оптимальное число нейронов по силуэту
%   sil_scores  - вектор средних силуэтов (max_size x 1)
%   accs        - вектор точности на обучающей выборке, % (max_size x 1)

if nargin < 1, max_size = 50;   end
if nargin < 2, n_sample = 1000; end

input_layer_size = 400;   % 20x20 изображений
num_labels       = 10;    % метки 1..10 (0 соответствует метке 10)
lambda           = 1;
options          = optimset('MaxIter', 50);

load('ex4data1.mat');     % X (5000x400), y (5000x1)
m = size(X, 1);

% Случайная подвыборка для расчёта силуэта
idx = randperm(m, min(n_sample, m));
Xs  = X(idx, :);
ys  = y(idx);

sil_scores = zeros(max_size, 1);
accs       = zeros(max_size, 1);

for h = 1:max_size
    fprintf('Скрытый слой: %d из %d ...\n', h, max_size);

    % Инициализация и обучение
    initial_Theta1 = randInitializeWeights(input_layer_size, h);
    initial_Theta2 = randInitializeWeights(h, num_labels);
    initial_nn_params = [initial_Theta1(:); initial_Theta2(:)];

    costFunction = @(p) nnCostFunction(p, input_layer_size, h, ...
                                       num_labels, X, y, lambda);
    nn_params = fmincg(costFunction, initial_nn_params, options);

    Theta1 = reshape(nn_params(1:h*(input_layer_size+1)), ...
                     h, input_layer_size+1);
    Theta2 = reshape(nn_params(h*(input_layer_size+1)+1:end), ...
                     num_labels, h+1);

    % Точность на обучающей выборке
    pred = predict(Theta1, Theta2, X);
    accs(h) = mean(pred == y) * 100;

    % Активации скрытого слоя на подвыборке
    Z = [ones(size(Xs, 1), 1), Xs] * Theta1';
    A = 1 ./ (1 + exp(-Z));

    % Коэффициент силуэта
    sil_scores(h) = silhouette_mean(A, ys);
end

% Поиск лучшего значения
[best_sil, best_size] = max(sil_scores);
fprintf('\nЛучшее число нейронов: %d (silhouette = %.4f, accuracy = %.2f%%)\n', ...
        best_size, best_sil, accs(best_size));

% График силуэта
figure;
plot(1:max_size, sil_scores, '-o', 'LineWidth', 1.5);
hold on;
plot(best_size, best_sil, 'r*', 'MarkerSize', 12, 'LineWidth', 2);
hold off;
grid on;
xlabel('Число нейронов в скрытом слое');
ylabel('Коэффициент силуэта (средний)');
title(sprintf('Силуэт по скрытому слою, оптимум: %d нейронов', best_size));
legend('Silhouette', sprintf('Максимум (%d)', best_size), 'Location', 'best');

end


function s = silhouette_mean(A, labels)
% Средний коэффициент силуэта для данных A (n x d) с метками labels (n x 1)

n = size(A, 1);

% Матрица евклидовых расстояний
sq = sum(A.^2, 2);
D  = sqrt(max(0, sq + sq' - 2 * (A * A')));

classes = unique(labels);
sil = zeros(n, 1);

for i = 1:n
    same = (labels == labels(i));
    same(i) = false;

    % Одиночный кластер: силуэт = 0
    if ~any(same)
        sil(i) = 0;
        continue;
    end

    % a(i) - среднее расстояние до своего кластера
    a = mean(D(i, same));

    % b(i) - минимальное среднее расстояние до другого кластера
    b = inf;
    for c = classes'
        if c == labels(i)
            continue;
        end
        mask = (labels == c);
        b = min(b, mean(D(i, mask)));
    end

    sil(i) = (b - a) / max(a, b);
end

s = mean(sil);

end
