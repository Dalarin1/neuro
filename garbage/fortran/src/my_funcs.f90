module my_funcs
    implicit none
contains

    elemental function mat_sigm(x) result(y)
        real, intent(in) :: x
        real :: y
        y = 1 / (1 + exp(-x))
    end function mat_sigm

    elemental function mat_sigm_dx(x) result(y)
        real, intent(in) :: x
        real :: y, temp
        temp = mat_sigm(x)
        y = temp * (1 - temp)
    end function mat_sigm_dx
    
    elemental function relu(x) result(y)
        real, intent(in) :: x
        real :: y
        y = max(0.0, x)
    end function relu

    elemental function relu_dx(x) result(y)
        real, intent(in) :: x
        real :: y
        if (x > 0.0) then
            y = 1.0
        else
            y = 0.0
        end if
    end function relu_dx

    elemental function leaky_relu(x) result(y)
        real, intent(in) :: x
        real, parameter :: alpha = 0.01
        real :: y
        if (x > 0.0) then
            y = x
        else
            y = alpha * x
        end if
    end function leaky_relu

    elemental function leaky_relu_dx(x) result(y)
        real, intent(in) :: x
        real, parameter :: alpha = 0.01
        real :: y
        if (x > 0.0) then
            y = 1.0
        else
            y = alpha
        end if
    end function leaky_relu_dx

    function softmax(arg, size) result(retval)
        integer, intent(in) :: size
        real, intent(in) :: arg(size)
        real :: retval(size)
        real :: exp_arg(size), exp_sum

        exp_arg = exp(arg - maxval(arg))
        exp_sum = sum(exp_arg)
        retval = exp_arg / exp_sum
    end function softmax

    ! Разворачивает 2D-матрицу в 1D вектор.
    function flatten(mat) result(vec)
        real, intent(in) :: mat(:, :)
        real :: vec(size(mat))
        vec = reshape(mat, [size(mat)])
    end function flatten

    ! Разворачивает 3D-тензор в 1D вектора
    function flatten3(mat) result(vec)
        real, intent(in) :: mat(:, :, :)
        real :: vec(size(mat))
        vec = reshape(mat, [size(mat)])
    end function flatten3

    ! Операция свертки 2D ядра над 2D матрицей
    ! in - исходная матрица
    ! conv - ядро свёртки
    function conv2d(in, conv) result(retval)
        real, intent(in) :: in(:, :)
        real, intent(in) :: conv(:, :)
        real :: retval(size(in,1) - size(conv,1) + 1, size(in,2) - size(conv,2) + 1)
        integer :: w, h, conv_w, conv_h, i, j

        w = size(in, dim=1)
        h = size(in, dim=2)
        conv_w = size(conv, dim=1)
        conv_h = size(conv, dim=2)

        do i = 1, w - conv_w + 1
            do j = 1, h - conv_h + 1
                retval(i, j) = sum(in(i:i+conv_w-1, j:j+conv_h-1) * conv)
            end do
        end do
    end function conv2d

    ! Прямой проход полносвязного слоя.
    ! x - входной слой, 1D вектор
    ! W - матрица весов между выходом и входом
    ! b - смещение слоя
    ! m - размерность выходного вектора
    ! n - размерность входного вектора
    ! do_sigm - какую операцию юзать
    ! do_sigm=.true.  -> сигмоида (для скрытых слоёв, если понадобятся)
    ! do_sigm=.false. -> softmax  (для выходного классификационного слоя)
    function forward_propagate_step(x, W, b, m, n, do_sigm) result(y)
        integer, intent(in) :: m, n
        real, intent(in) :: x(n)
        real, intent(in) :: W(m, n)
        real, intent(in) :: b
        logical, intent(in) :: do_sigm
        real :: y(m)
        if (do_sigm) then
            y = 1.0 / (1.0 + exp(-(MATMUL(W, x) + b)))
        else
            y = softmax(MATMUL(W, x) + b, m)
        end if
    end function forward_propagate_step

    function cross_entropy_loss(y_true, y_pred, size) result(loss)
        integer, intent(in) :: size
        real, intent(in) :: y_true(size), y_pred(size)
        real :: loss
        loss = -sum(y_true * log(y_pred + 1.0e-9))
    end function cross_entropy_loss


    ! Шаг обратного распространения ошибки в полносвязном слое, 
    ! с SIGMOID в качестве функции активации

    ! x - слой входных данных
    ! W - матрица весов между x и следующим слоем (х + 1)
    ! b - сдвиг для слоя х
    ! d_out - градиент следующего (х+1) слоя
    ! dW - градиент для матрицы весов
    ! db - градиент для сдвига
    ! d_input - градиент для входного слоя (х)
    ! m - размер следующего слоя (х+1)
    ! n - размер слоя х   
    subroutine backward_step(x, W, b, d_out, dW, db, d_input, m, n)
        integer, intent(in) :: m
        integer, intent(in) :: n
        real, intent(in) :: x(n)
        real, intent(in) :: W(m, n)
        real, intent(in) :: b
        real, intent(in) :: d_out(m)
        real, intent(out) :: dW(m, n)
        real, intent(out) :: db
        real, intent(out) :: d_input(n)

        real :: z(m)
        real :: d_activation(m)
        integer :: i, j

        do i = 1, m
            z(i) = sum(W(i, :) * x) + b
        end do

        do i = 1, m
            d_activation(i) = d_out(i) * mat_sigm_dx(z(i))
        end do

        do i = 1, m
            do j = 1, n
                dW(i, j) = d_activation(i) * x(j)
            end do
        end do

        db = sum(d_activation)

        do j = 1, n
            d_input(j) = sum(W(:, j) * d_activation)
        end do

    end subroutine backward_step

    ! Backward для ВЫХОДНОГО слоя (softmax + cross-entropy, комбинированный
    ! градиент). d_out здесь - это УЖЕ (y_pred - y_true) = dL/dz напрямую,
    ! поэтому домножать на производную активации не нужно.
    ! x - входной слой, 1D вектор
    ! W - матрица весов между выходом и входом
    ! b - смещение слоя
    ! m - размерность выходного вектора
    ! n - размерность входного вектора
    subroutine backward_output_step(x, W, d_out, dW, db, d_input, m, n)
        integer, intent(in) :: m, n
        real, intent(in) :: x(n)
        real, intent(in) :: W(m, n)
        real, intent(in) :: d_out(m)
        real, intent(out) :: dW(m, n)
        real, intent(out) :: db
        real, intent(out) :: d_input(n)
        integer :: i, j

        do i = 1, m
            do j = 1, n
                dW(i, j) = d_out(i) * x(j)
            end do
        end do

        db = sum(d_out)

        do j = 1, n
            d_input(j) = sum(W(:, j) * d_out)
        end do
    end subroutine backward_output_step

    ! Backward для свёрточного слоя.
    ! x       - вход, к которому применялась свёртка 2D
    ! conv    - ядро свёртки 2D
    ! d_out   - Градиент выходного слоя
    ! dConv   - градиент для ядра свёртки
    ! db      - градиент для смещения
    ! d_input - градииент для входа х
    subroutine backward_step_conv(x, conv, d_out, dConv, db, d_input)
        real, intent(in) :: x(:, :)
        real, intent(in) :: conv(:, :)
        real, intent(in) :: d_out(:, :)
        real, intent(out) :: dConv(:, :)
        real, intent(out) :: db
        real, intent(out) :: d_input(:, :)

        integer :: F, pad
        real, allocatable :: d_out_padded(:, :)
        real, allocatable :: conv_flipped(:, :)

        dConv = conv2d(x, d_out)

        db = sum(d_out)

        F = size(conv, dim=1)
        pad = F - 1

        allocate(conv_flipped(size(conv,1), size(conv,2)))
        conv_flipped = conv(F:1:-1, F:1:-1)

        allocate(d_out_padded(size(d_out,1) + 2*pad, size(d_out,2) + 2*pad))
        d_out_padded = 0.0
        d_out_padded(pad+1 : pad+size(d_out,1), pad+1 : pad+size(d_out,2)) = d_out

        d_input = conv2d(d_out_padded, conv_flipped)

        deallocate(conv_flipped)
        deallocate(d_out_padded)

    end subroutine backward_step_conv

    ! Обновляет веса и смещение, зная градиенты
    ! W - матрица весов
    ! b - смещение
    ! dW - градиент для данной матрицы весов
    ! db - градиент для данного смещения
    ! learning_rate - скорость обучения
    ! m, n - размерность матрицы весов  
    subroutine update_weights(W, b, dW, db, learning_rate, m, n)
        integer, intent(in) :: m, n
        real, intent(inout) :: W(m, n), b
        real, intent(in) :: dW(m, n), db
        real, intent(in) :: learning_rate

        W = W - learning_rate * dW
        b = b - learning_rate * db
    end subroutine update_weights

    elemental function clip(x, limit) result(y)
        real, intent(in) :: x, limit
        real :: y
        y = max(-limit, min(limit, x))
    end function clip
    
    ! === MAX POOLING 2x2, stride=2, K каналов ===
    ! x         : (K, H, W) - вход, H и W должны быть чётными
    ! y         : (K, H/2, W/2) - результат
    ! max_i,max_j: индексы (0 или 1) внутри каждого блока 2x2, где был максимум -
    !              запоминаем их для backward
    subroutine maxpool2x2_forward(x, y, max_i, max_j, K, H, W)
        integer, intent(in) :: K, H, W
        real, intent(in) :: x(K, H, W)
        real, intent(out) :: y(K, H/2, W/2)
        integer, intent(out) :: max_i(K, H/2, W/2), max_j(K, H/2, W/2)
        integer :: k_idx, i, j, bi, bj, best_i, best_j
        real :: best_val, val
 
        do k_idx = 1, K
            do i = 1, H/2
                do j = 1, W/2
                    best_val = -huge(1.0)
                    best_i = 0
                    best_j = 0
                    do bi = 0, 1
                        do bj = 0, 1
                            val = x(k_idx, (i-1)*2 + 1 + bi, (j-1)*2 + 1 + bj)
                            if (val > best_val) then
                                best_val = val
                                best_i = bi
                                best_j = bj
                            end if
                        end do
                    end do
                    y(k_idx, i, j) = best_val
                    max_i(k_idx, i, j) = best_i
                    max_j(k_idx, i, j) = best_j
                end do
            end do
        end do
    end subroutine maxpool2x2_forward
 
    ! Backward для maxpool: градиент идёт ТОЛЬКО в ту клетку блока 2x2,
    ! откуда был взят максимум на forward-проходе, остальные клетки
    ! получают 0 - "маршрутизация" градиента.
    subroutine maxpool2x2_backward(d_out, max_i, max_j, d_x, K, H, W)
        integer, intent(in) :: K, H, W
        real, intent(in) :: d_out(K, H/2, W/2)
        integer, intent(in) :: max_i(K, H/2, W/2), max_j(K, H/2, W/2)
        real, intent(out) :: d_x(K, H, W)
        integer :: k_idx, i, j
 
        d_x = 0.0
 
        do k_idx = 1, K
            do i = 1, H/2
                do j = 1, W/2
                    d_x(k_idx, (i-1)*2 + 1 + max_i(k_idx,i,j), (j-1)*2 + 1 + max_j(k_idx,i,j)) = &
                        d_out(k_idx, i, j)
                end do
            end do
        end do
    end subroutine maxpool2x2_backward

end module my_funcs