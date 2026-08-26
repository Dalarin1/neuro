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

end module my_funcs


program main
    use my_funcs
    use mnist_reader
    implicit none

    integer, parameter :: input_size = 784
    integer, parameter :: hidden_1_size = 32
    integer, parameter :: hidden_2_size = 32
    integer, parameter :: output_size = 10
    integer, parameter :: batch_size = 12
    integer, parameter :: num_batches = 60000 / batch_size   ! 5000

    integer, parameter :: num_epochs = 20
    real, parameter :: learning_rate = 0.1

    real :: input_layer(input_size)
    real :: hidden_layer_1(hidden_1_size)
    real :: hidden_layer_2(hidden_2_size)
    real :: output_layer(output_size)

    real :: W_i_h1(hidden_1_size, input_size)
    real :: W_h1_h2(hidden_2_size, hidden_1_size)
    real :: W_h2_o(output_size, hidden_2_size)

    real :: b_i_h1, b_h1_h2, b_h2_o

    real :: dW_i_h1(hidden_1_size, input_size)
    real :: dW_h1_h2(hidden_2_size, hidden_1_size)
    real :: dW_h2_o(output_size, hidden_2_size)
    real :: db_i_h1, db_h1_h2, db_h2_o

    real :: dW_i_h1_acc(hidden_1_size, input_size)
    real :: dW_h1_h2_acc(hidden_2_size, hidden_1_size)
    real :: dW_h2_o_acc(output_size, hidden_2_size)
    real :: db_i_h1_acc, db_h1_h2_acc, db_h2_o_acc

    ! Градиенты для слоёв
    real :: d_out_output(output_size)      ! dL/dz на выходном слое = y_pred - y_true
    real :: d_out_hidden2(hidden_2_size)   ! dL/dy на hidden2 (приходит с выхода)
    real :: d_out_hidden1(hidden_1_size)   ! dL/dy на hidden1 (приходит с hidden2)
    real :: d_unused(input_size)           ! градиент "по входу сети" - никому не нужен, но обязателен по сигнатуре

    real :: train_images(784, 60000)
    integer :: train_labels(60000)
    logical :: train_dataset_loaded

    real :: test_images(784, 10000)
    integer :: test_labels(10000)
    logical :: test_dataset_loaded
    integer :: correct_count
    integer :: predicted_label

    real :: y_true(output_size)

    real :: epoch_loss
    integer :: epoch, batch, sample, idx

    call random_seed()
    call random_number(W_i_h1)
    call random_number(W_h1_h2)
    call random_number(W_h2_o)
    W_i_h1 = W_i_h1 - 0.5
    W_h1_h2 = W_h1_h2 - 0.5
    W_h2_o = W_h2_o - 0.5

    call random_number(b_i_h1)
    call random_number(b_h1_h2)
    call random_number(b_h2_o)
    b_i_h1 = b_i_h1 - 0.5
    b_h1_h2 = b_h1_h2 - 0.5
    b_h2_o = b_h2_o - 0.5

    call get_train_data(train_images, train_labels, train_dataset_loaded)

    if (.not. train_dataset_loaded) then
        print *, "Не удалось загрузить mnist-in-csv/mnist_train.csv"
        stop
    end if

    do epoch = 1, num_epochs

        epoch_loss = 0.0

        do batch = 1, num_batches

            dW_i_h1_acc = 0.0
            dW_h1_h2_acc = 0.0
            dW_h2_o_acc = 0.0
            db_i_h1_acc = 0.0
            db_h1_h2_acc = 0.0
            db_h2_o_acc = 0.0

            do sample = 1, batch_size

                idx = (batch - 1) * batch_size + sample

                y_true = 0.0
                input_layer = train_images(:, idx)

                hidden_layer_1 = forward_propagate_step(input_layer, W_i_h1, b_i_h1, &
                                                         hidden_1_size, input_size, .true.)
                hidden_layer_2 = forward_propagate_step(hidden_layer_1, W_h1_h2, b_h1_h2, &
                                                         hidden_2_size, hidden_1_size, .true.)
                output_layer = forward_propagate_step(hidden_layer_2, W_h2_o, b_h2_o, &
                                                       output_size, hidden_2_size, .false.)


                y_true(train_labels(idx) + 1) = 1.0

                epoch_loss = epoch_loss + cross_entropy_loss(y_true, output_layer, output_size)


                d_out_output = output_layer - y_true

                ! Backprop: output -> hidden2 
                call backward_output_step(hidden_layer_2, W_h2_o, d_out_output, &
                                           dW_h2_o, db_h2_o, d_out_hidden2, &
                                           output_size, hidden_2_size)

                ! Backprop: hidden2 -> hidden1 
                call backward_step(hidden_layer_1, W_h1_h2, b_h1_h2, d_out_hidden2, &
                                    dW_h1_h2, db_h1_h2, d_out_hidden1, &
                                    hidden_2_size, hidden_1_size)

                ! Backprop: hidden1 -> input
                call backward_step(input_layer, W_i_h1, b_i_h1, d_out_hidden1, &
                                    dW_i_h1, db_i_h1, d_unused, &
                                    hidden_1_size, input_size)

                dW_i_h1_acc = dW_i_h1_acc + dW_i_h1 / real(batch_size)
                dW_h1_h2_acc = dW_h1_h2_acc + dW_h1_h2 / real(batch_size)
                dW_h2_o_acc = dW_h2_o_acc + dW_h2_o / real(batch_size)

                db_i_h1_acc = db_i_h1_acc + db_i_h1 / real(batch_size)
                db_h1_h2_acc = db_h1_h2_acc + db_h1_h2 / real(batch_size)
                db_h2_o_acc = db_h2_o_acc + db_h2_o / real(batch_size)

            end do

            call update_weights(W_i_h1, b_i_h1, dW_i_h1_acc, db_i_h1_acc, &
                                 learning_rate, hidden_1_size, input_size)
            call update_weights(W_h1_h2, b_h1_h2, dW_h1_h2_acc, db_h1_h2_acc, &
                                 learning_rate, hidden_2_size, hidden_1_size)
            call update_weights(W_h2_o, b_h2_o, dW_h2_o_acc, db_h2_o_acc, &
                                 learning_rate, output_size, hidden_2_size)

            if (mod(batch, 500) == 0) then
                print *, "Epoch ", epoch, " Batch ", batch, &
                         " Avg loss (last batch): ", epoch_loss / real(batch * batch_size)
            end if

        end do

        print *, "=== Epoch ", epoch, " finished. Avg loss: ", epoch_loss / 60000.0, " ==="

    end do

    print *, "Обучение завершено."

    ! === ПРОВЕРКА НА ТЕСТОВОМ ДАТАСЕТЕ ===
    call get_test_data(test_images, test_labels, test_dataset_loaded)

    if (.not. test_dataset_loaded) then
        print *, "Не удалось загрузить mnist-in-csv/mnist_test.csv"
        stop
    end if

    correct_count = 0

    do idx = 1, 10000
        input_layer = test_images(:, idx)

        hidden_layer_1 = forward_propagate_step(input_layer, W_i_h1, b_i_h1, &
                                                 hidden_1_size, input_size, .true.)
        hidden_layer_2 = forward_propagate_step(hidden_layer_1, W_h1_h2, b_h1_h2, &
                                                 hidden_2_size, hidden_1_size, .true.)
        output_layer = forward_propagate_step(hidden_layer_2, W_h2_o, b_h2_o, &
                                               output_size, hidden_2_size, .false.)

        ! predicted_label в диапазоне 0..9, maxloc возвращает индекс 1..10
        predicted_label = maxloc(output_layer, dim=1) - 1

        if (predicted_label == test_labels(idx)) then
            correct_count = correct_count + 1
        end if
    end do

    print *, ""
    print *, "=== Test accuracy: ", real(correct_count) / 10000.0 * 100.0, "% (", &
             correct_count, "/ 10000) ==="

    ! Сохраняем веса для слопной рисовалки
    open(unit=30, file="weights.bin", access="stream", form="unformatted", &
         status="replace", action="write")
    write(30) W_i_h1
    write(30) W_h1_h2
    write(30) W_h2_o
    write(30) b_i_h1
    write(30) b_h1_h2
    write(30) b_h2_o
    close(30)

    print *, "Веса сохранены в weights.bin"

end program main