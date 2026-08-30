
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