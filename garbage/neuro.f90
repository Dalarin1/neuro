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

    function softmax(arg, size) result(retval)
        integer, intent(in) :: size
        real, intent(in) :: arg(size)
        real :: retval(size)
        real :: exp_arg(size), exp_sum

        exp_arg = exp(arg - maxval(arg))
        exp_sum = sum(exp_arg)
        retval = exp_arg / exp_sum

    end function softmax

    elemental function relu(arg) result(retval)
        real, intent(in) :: arg
        real :: retval
        if (arg > 0) then
            retval = arg
        else
            retval = 0
        end if
    end function relu

    elemental function relu_derivative(arg) result(retval)
        real, intent(in) :: arg
        real :: retval
        if (arg > 0) then
            retval = 1
        else
            retval = 0
        end if
    end function relu_derivative

    function forward_propagate_step(x, W, b, m, n, do_sigm) result(y)
        integer, intent(in) :: m, n
        real, intent(in) :: x(n)
        real, intent(in) :: W(m, n)
        real, intent(in) :: b
        logical, intent(in) :: do_sigm
        real :: y(m)
        if (do_sigm) then
            y = mat_sigm(MATMUL(W, x) + b)
        else
            y = softmax(MATMUL(W, x) + b, m)
        end if
    end function forward_propagate_step

    function mse_loss(y_true, y_pred, size) result(loss)
        integer, intent(in) :: size
        real, intent(in) :: y_true(size), y_pred(size)
        real :: loss
        loss = sum((y_true - y_pred) ** 2) / size
    end function mse_loss

    function mse_derivative(y_true, y_pred, size) result(d_loss)
        integer, intent(in) :: size
        real, intent(in) :: y_true(size), y_pred(size)
        real :: d_loss(size)
        d_loss = 2 * (y_pred - y_true) / size
    end function mse_derivative

    ! Backward-шаг для СКРЫТОГО слоя с сигмоидой.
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

    ! Backward-шаг для ВЫХОДНОГО слоя (softmax + cross-entropy).
    subroutine backward_output_step(x, W, d_out, dW, db, d_input, m, n)
        integer, intent(in) :: m
        integer, intent(in) :: n
        real, intent(in) :: x(n)
        real, intent(in) :: W(m, n)
        real, intent(in) :: d_out(m)   ! = y_pred - y_true, уже dL/dz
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

    subroutine update_weights(W, b, dW, db, learning_rate, m, n)
        integer, intent(in) :: m, n
        real, intent(inout) :: W(m, n), b
        real, intent(in) :: dW(m, n), db
        real, intent(in) :: learning_rate

        W = W - learning_rate * dW
        b = b - learning_rate * db

    end subroutine update_weights

    function cross_entropy_loss(y_true, y_pred, size) result(loss)
        integer, intent(in) :: size
        real, intent(in) :: y_true(size), y_pred(size)
        real :: loss
        loss = -sum(y_true * log(y_pred + 1.0e-9))
    end function cross_entropy_loss


    function cross_entropy_loss_derivative(y_true, y_pred, size) result(d_loss)
        integer, intent(in) :: size
        real, intent(in) :: y_true(size), y_pred(size)
        real :: d_loss(size)
        d_loss = -y_true / (y_pred + 1.0e-9)
    end function cross_entropy_loss_derivative

    function conv2d(in, conv) result(retval)
        real, intent(in) :: in(:, :)
        real, intent(in) :: conv(:, :)
        real :: retval(size(in, dim=1) - size(conv, dim=1) + 1, &
                        size(in, dim=2) - size(conv, dim=2) + 1)
        integer :: h, w, i, j
        integer :: conv_w, conv_h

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

    function flatten(mat) result(vec)
        integer, intent(in) :: mat (:, :)
        integer :: vec(size(mat))
        
        vec = reshape(mat, [size(mat)])        
        
    end function flatten

end module my_funcs