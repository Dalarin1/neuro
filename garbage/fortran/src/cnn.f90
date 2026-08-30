program main
    use my_funcs
    use mnist_reader
    implicit none

    integer, parameter :: input_h = 28
    integer, parameter :: input_w = 28
    integer, parameter :: hidden_1_h  = 26
    integer, parameter :: hidden_1_w = 26
    integer, parameter :: pool_h = 13   ! 26/2, после MaxPool2x2
    integer, parameter :: pool_w = 13
    integer, parameter :: hidden_2_h = 11   ! 13-3+1, conv_2 после pooling
    integer, parameter :: hidden_2_w = 11

    integer, parameter :: output_size = 10
    integer, parameter :: conv_size = 3
    integer, parameter :: K = 8       ! число фильтров 1-го свёрточного слоя
    integer, parameter :: K_out = 4  ! число фильтров 2-го свёрточного слоя

    integer, parameter :: batch_size = 12
    integer, parameter :: num_batches = 60000 / batch_size

    integer, parameter :: num_epochs = 20
    real, parameter :: learning_rate = 0.01

    real :: input_layer(input_h, input_w)
    real :: hidden_layer_1_z(K, hidden_1_h, hidden_1_w)
    real :: hidden_layer_1(K, hidden_1_h, hidden_1_w)

    ! Результат MaxPooling - вход для второго conv-слоя
    real :: pooled_layer(K, pool_h, pool_w)
    integer :: pool_max_i(K, pool_h, pool_w), pool_max_j(K, pool_h, pool_w)

    real :: hidden_layer_2_temp(hidden_2_h, hidden_2_w)
    real :: hidden_layer_2_z(K_out, hidden_2_h, hidden_2_w)
    real :: hidden_layer_2(K_out, hidden_2_h, hidden_2_w)

    real :: output_layer(output_size)

    real :: conv_1(K, conv_size, conv_size)
    real :: b_conv_1(K)

    ! БАГ БЫЛ: conv_2 объявлен верно (4D), но b_conv_2/db_conv_2 - НЕТ
    ! (были размера K вместо K_out - bias принадлежит ВЫХОДНОМУ фильтру)
    real :: conv_2(K_out, K, conv_size, conv_size)
    real :: b_conv_2(K_out)

    ! БАГ БЫЛ: K вместо K_out в размере W_h2_o - hidden_layer_2 имеет K_out каналов
    real :: W_h2_o(output_size, K_out * hidden_2_h * hidden_2_w)
    real :: b_h2_o

    real :: d_out_output(output_size)
    real :: d_out_hidden_2_flat(K_out * hidden_2_h * hidden_2_w)
    real :: d_out_hidden_2(K_out, hidden_2_h, hidden_2_w)
    real :: d_out_hidden_1(K, hidden_1_h, hidden_1_w)
    real :: d_out_pooled(K, pool_h, pool_w)   ! градиент ПОСЛЕ pooling (перед conv_2)
    real :: d_unused(input_h, input_w)

    real :: dConv_1(K, conv_size, conv_size)
    real :: db_conv_1(K)
    real :: dConv_2(K_out, K, conv_size, conv_size)
    real :: db_conv_2(K_out)
    real :: dW_h2_o(output_size, K_out * hidden_2_h * hidden_2_w)
    real :: db_h2_o

    real :: dConv_1_acc(K, conv_size, conv_size)
    real :: db_conv_1_acc(K)
    real :: dConv_2_acc(K_out, K, conv_size, conv_size)
    real :: db_conv_2_acc(K_out)
    real :: dW_h2_o_acc(output_size, K_out * hidden_2_h * hidden_2_w)
    real :: db_h2_o_acc

    ! Временные переменные для backward ОДНОЙ пары (k_out_idx, k_idx) -
    ! просто скаляр/матрица 3x3, без лишней размерности K
    real :: dConv_2_temp(conv_size, conv_size)
    real :: db_conv_2_temp
    real :: d_input_temp(pool_h, pool_w)

    real :: dConv_1_k(conv_size, conv_size)
    real :: db_conv_1_k
    integer :: k_idx, k_out_idx

    real :: train_images(60000, 28, 28)
    integer :: train_labels(60000)
    logical :: train_dataset_loaded

    real :: test_images(10000, 28, 28)
    integer :: test_labels(10000)
    logical :: test_dataset_loaded
    integer :: correct_count
    integer :: predicted_label

    real :: y_true(output_size)

    real :: epoch_loss
    integer :: epoch, batch, sample, idx

    integer :: shuffled_idx(60000)
    integer :: tmp_idx, rand_pos
    real :: rand_val

    call random_seed()
    call random_number(conv_1)
    call random_number(conv_2)
    call random_number(W_h2_o)

    conv_1 = (conv_1 - 0.5) * 0.2
    conv_2 = (conv_2 - 0.5) * 0.2
    b_conv_1 = 0.0
    b_conv_2 = 0.0

    W_h2_o = (W_h2_o - 0.5) * (1.0 / sqrt(real(K_out * hidden_2_h * hidden_2_w)))
    b_h2_o = 0.0

    call get_train_data_matrix(train_images, train_labels, train_dataset_loaded)

    if (.not. train_dataset_loaded) then
        print *, "Не удалось загрузить mnist-in-csv/mnist_train.csv"
        stop
    end if

    do idx = 1, 60000
        shuffled_idx(idx) = idx
    end do

    do epoch = 1, num_epochs
        epoch_loss = 0.0

        do idx = 60000, 2, -1
            call random_number(rand_val)
            rand_pos = int(rand_val * idx) + 1
            tmp_idx = shuffled_idx(idx)
            shuffled_idx(idx) = shuffled_idx(rand_pos)
            shuffled_idx(rand_pos) = tmp_idx
        end do

        do batch = 1, num_batches

            dConv_1_acc = 0.0
            db_conv_1_acc = 0.0
            dConv_2_acc = 0.0
            db_conv_2_acc = 0.0
            dW_h2_o_acc = 0.0
            db_h2_o_acc = 0.0

            do sample = 1, batch_size

                idx = (batch - 1) * batch_size + sample
                y_true = 0.0
                y_true(train_labels(shuffled_idx(idx)) + 1) = 1.0

                input_layer = train_images(shuffled_idx(idx), :, :)

                ! === Forward: слой 1 ===
                do k_idx = 1, K
                    hidden_layer_1_z(k_idx, :, :) = conv2d(input_layer, conv_1(k_idx, :, :)) + b_conv_1(k_idx)
                end do
                hidden_layer_1 = leaky_relu(hidden_layer_1_z)

                ! === MaxPooling 2x2 ===
                call maxpool2x2_forward(hidden_layer_1, pooled_layer, pool_max_i, pool_max_j, &
                                        K, hidden_1_h, hidden_1_w)

                ! === Forward: слой 2 (полная многоканальная свёртка, вход - pooled_layer) ===
                do k_out_idx = 1, K_out
                    hidden_layer_2_temp = 0.0
                    do k_idx = 1, K
                        hidden_layer_2_temp = hidden_layer_2_temp &
                            + conv2d(pooled_layer(k_idx, :, :), conv_2(k_out_idx, k_idx, :, :))
                    end do
                    hidden_layer_2_z(k_out_idx, :, :) = hidden_layer_2_temp + b_conv_2(k_out_idx)
                end do
                hidden_layer_2 = leaky_relu(hidden_layer_2_z)

                output_layer = forward_propagate_step(flatten3(hidden_layer_2), W_h2_o, b_h2_o, &
                                                       output_size, K_out * hidden_2_h * hidden_2_w, .false.)

                epoch_loss = epoch_loss + cross_entropy_loss(y_true, output_layer, output_size)

                d_out_output = output_layer - y_true

                ! === Backward: полносвязный слой ===
                call backward_output_step(flatten3(hidden_layer_2), W_h2_o, d_out_output, &
                                           dW_h2_o, db_h2_o, d_out_hidden_2_flat, &
                                           output_size, K_out * hidden_2_h * hidden_2_w)

                d_out_hidden_2 = reshape(d_out_hidden_2_flat, [K_out, hidden_2_h, hidden_2_w])
                d_out_hidden_2 = d_out_hidden_2 * leaky_relu_dx(hidden_layer_2_z)

                ! === Backward: слой 2 -> pooled_layer ===
                d_out_pooled = 0.0
                do k_out_idx = 1, K_out
                    do k_idx = 1, K
                        call backward_step_conv(pooled_layer(k_idx, :, :), conv_2(k_out_idx, k_idx, :, :), &
                                                 d_out_hidden_2(k_out_idx, :, :), &
                                                 dConv_2_temp, db_conv_2_temp, d_input_temp)

                        dConv_2(k_out_idx, k_idx, :, :) = dConv_2_temp
                        db_conv_2(k_out_idx) = db_conv_2_temp

                        d_out_pooled(k_idx, :, :) = d_out_pooled(k_idx, :, :) + d_input_temp
                    end do
                end do

                ! === Backward: pooled_layer -> hidden_1 (через MaxPool) ===
                call maxpool2x2_backward(d_out_pooled, pool_max_i, pool_max_j, d_out_hidden_1, &
                                          K, hidden_1_h, hidden_1_w)

                ! Домножаем на производную LeakyReLU первого слоя (d_out_hidden_1
                ! сейчас - это dErr/d(hidden_layer_1 ПОСЛЕ активации), нужно
                ! перевести в dErr/d(hidden_layer_1_z ДО активации))
                d_out_hidden_1 = d_out_hidden_1 * leaky_relu_dx(hidden_layer_1_z)

                ! === Backward: слой 1 -> вход ===
                do k_idx = 1, K
                    call backward_step_conv(input_layer, conv_1(k_idx, :, :), d_out_hidden_1(k_idx, :, :), &
                                             dConv_1_k, db_conv_1_k, d_unused)
                    dConv_1(k_idx, :, :) = dConv_1_k
                    db_conv_1(k_idx) = db_conv_1_k
                end do

                dConv_1_acc = dConv_1_acc + dConv_1 / real(batch_size)
                db_conv_1_acc = db_conv_1_acc + db_conv_1 / real(batch_size)
                dConv_2_acc = dConv_2_acc + dConv_2 / real(batch_size)
                db_conv_2_acc = db_conv_2_acc + db_conv_2 / real(batch_size)
                dW_h2_o_acc = dW_h2_o_acc + dW_h2_o / real(batch_size)
                db_h2_o_acc = db_h2_o_acc + db_h2_o / real(batch_size)

            end do

            dConv_1_acc = clip(dConv_1_acc, 1.0)
            db_conv_1_acc = clip(db_conv_1_acc, 1.0)
            dConv_2_acc = clip(dConv_2_acc, 1.0)
            db_conv_2_acc = clip(db_conv_2_acc, 1.0)
            dW_h2_o_acc = clip(dW_h2_o_acc, 1.0)
            db_h2_o_acc = clip(db_h2_o_acc, 1.0)

            call update_weights(W_h2_o, b_h2_o, dW_h2_o_acc, db_h2_o_acc, &
                                 learning_rate, output_size, K_out * hidden_2_h * hidden_2_w)

            do k_out_idx = 1, K_out
                b_conv_2(k_out_idx) = b_conv_2(k_out_idx) - learning_rate * db_conv_2_acc(k_out_idx)
                do k_idx = 1, K
                    conv_2(k_out_idx, k_idx, :, :) = conv_2(k_out_idx, k_idx, :, :) &
                        - learning_rate * dConv_2_acc(k_out_idx, k_idx, :, :)
                end do
            end do

            do k_idx = 1, K
                call update_weights(conv_1(k_idx, :, :), b_conv_1(k_idx), &
                                     dConv_1_acc(k_idx, :, :), db_conv_1_acc(k_idx), &
                                     learning_rate, conv_size, conv_size)
            end do

            if (mod(batch, 500) == 0) then
                print *, "Epoch ", epoch, " Batch ", batch, &
                         " Avg loss (so far): ", epoch_loss / real(batch * batch_size)
            end if

        end do

        print *, "=== Epoch ", epoch, " finished. Avg loss: ", epoch_loss / 60000.0, " ==="
    end do

    print *, "Обучение завершено."

    call get_test_data_matrix(test_images, test_labels, test_dataset_loaded)

    if (.not. test_dataset_loaded) then
        print *, "Не удалось загрузить mnist-in-csv/mnist_test.csv"
        stop
    end if

    correct_count = 0

    do idx = 1, 10000
        input_layer = test_images(idx, :, :)

        do k_idx = 1, K
            hidden_layer_1_z(k_idx, :, :) = conv2d(input_layer, conv_1(k_idx, :, :)) + b_conv_1(k_idx)
        end do
        hidden_layer_1 = leaky_relu(hidden_layer_1_z)

        call maxpool2x2_forward(hidden_layer_1, pooled_layer, pool_max_i, pool_max_j, &
                                K, hidden_1_h, hidden_1_w)

        do k_out_idx = 1, K_out
            hidden_layer_2_temp = 0.0
            do k_idx = 1, K
                hidden_layer_2_temp = hidden_layer_2_temp &
                    + conv2d(pooled_layer(k_idx, :, :), conv_2(k_out_idx, k_idx, :, :))
            end do
            hidden_layer_2_z(k_out_idx, :, :) = hidden_layer_2_temp + b_conv_2(k_out_idx)
        end do
        hidden_layer_2 = leaky_relu(hidden_layer_2_z)

        output_layer = forward_propagate_step(flatten3(hidden_layer_2), W_h2_o, b_h2_o, &
                                               output_size, K_out * hidden_2_h * hidden_2_w, .false.)

        predicted_label = maxloc(output_layer, dim=1) - 1

        if (predicted_label == test_labels(idx)) then
            correct_count = correct_count + 1
        end if
    end do

    print *, ""
    print *, "=== Test accuracy: ", real(correct_count) / 10000.0 * 100.0, "% (", &
             correct_count, "/ 10000) ==="

    open(unit=30, file="weights_cnn.bin", access="stream", form="unformatted", &
         status="replace", action="write")
    write(30) conv_1
    write(30) b_conv_1
    write(30) conv_2
    write(30) b_conv_2
    write(30) W_h2_o
    write(30) b_h2_o
    close(30)

    print *, "Веса сохранены в weights_cnn.bin"

end program main