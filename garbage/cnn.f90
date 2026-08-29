program main
    use my_funcs
    use mnist_reader
    implicit none

    integer, parameter :: input_h = 28
    integer, parameter :: input_w = 28
    integer, parameter :: hidden_h  = 26
    integer, parameter :: hidden_w = 26
    integer, parameter :: output_size = 10
    integer, parameter :: conv_size = 3
    integer, parameter :: K = 8   ! число фильтров свёрточного слоя

    integer, parameter :: batch_size = 12
    integer, parameter :: num_batches = 60000 / batch_size   ! 5000

    integer, parameter :: num_epochs = 20
    real, parameter :: learning_rate = 0.1

    real :: input_layer(input_h, input_w)
    ! Теперь это не матрица, а СТОПКА из K матриц - 3D тензор
    real :: hidden_layer_z(K, hidden_h, hidden_w)   ! ДО активации
    real :: hidden_layer(K, hidden_h, hidden_w)     ! ПОСЛЕ активации
    real :: output_layer(output_size)

    ! conv теперь K отдельных ядер 3x3 - по одному на каждый фильтр
    real :: conv(K, conv_size, conv_size)
    real :: b_conv(K)

    ! W_h_o теперь принимает на вход K*26*26 чисел вместо 1*26*26
    real :: W_h_o(output_size, K * hidden_h * hidden_w)
    real :: b_h_o

    ! Слоевые градиенты
    real :: d_out_output(output_size)
    real :: d_out_hidden_flat(K * hidden_h * hidden_w)
    real :: d_out_hidden(K, hidden_h, hidden_w)
    real :: d_unused(input_h, input_w)

    ! Градиенты за ОДИН пример
    real :: dConv(K, conv_size, conv_size)
    real :: db_conv(K)
    real :: dW_h_o(output_size, K * hidden_h * hidden_w)
    real :: db_h_o

    ! Аккумуляторы градиента за батч
    real :: dConv_acc(K, conv_size, conv_size)
    real :: db_conv_acc(K)
    real :: dW_h_o_acc(output_size, K * hidden_h * hidden_w)
    real :: db_h_o_acc

    ! Временные переменные для backward одного фильтра
    real :: dConv_k(conv_size, conv_size)
    real :: db_conv_k
    integer :: k_idx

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

    ! Массив индексов для перемешивания порядка обучающих примеров
    integer :: shuffled_idx(60000)
    integer :: tmp_idx, rand_pos
    real :: rand_val

    call random_seed()
    call random_number(conv)
    call random_number(W_h_o)

    ! Веса ядер свёртки - маленький случайный разброс вокруг нуля
    conv = (conv - 0.5) * 0.2
    b_conv = 0.0   ! все K bias стартуют с нуля (защита от dead ReLU)

    ! Веса полносвязного слоя - масштаб зависит от числа входов (K*26*26)
    W_h_o = (W_h_o - 0.5) * (1.0 / sqrt(real(K * hidden_h * hidden_w)))
    b_h_o = 0.0

    call get_train_data_matrix(train_images, train_labels, train_dataset_loaded)

    if (.not. train_dataset_loaded) then
        print *, "Не удалось загрузить mnist-in-csv/mnist_train.csv"
        stop
    end if

    ! Изначально индексы по порядку 1..60000
    do idx = 1, 60000
        shuffled_idx(idx) = idx
    end do

    do epoch = 1, num_epochs
        epoch_loss = 0.0

        ! Перемешиваем индексы заново перед каждой эпохой (Fisher-Yates shuffle).
        ! Без этого, если исходные данные в CSV идут не вперемешку (например,
        ! сгруппированы по цифрам), мини-батчи оказываются "однородными"
        ! по классу - градиент каждого батча тянет веса к текущей цифре,
        ! а следующий батч тут же утягивает в другую сторону. Сеть не
        ! успевает выучить общие признаки, а просто "дёргается" вслед
        ! за локальным сегментом данных.
        do idx = 60000, 2, -1
            call random_number(rand_val)
            rand_pos = int(rand_val * idx) + 1
            tmp_idx = shuffled_idx(idx)
            shuffled_idx(idx) = shuffled_idx(rand_pos)
            shuffled_idx(rand_pos) = tmp_idx
        end do

        do batch = 1, num_batches

            ! БАГ БЫЛ ЗДЕСЬ: аккумуляторы обнулялись раз в ЭПОХУ (вне цикла
            ! по batch), а не раз в БАТЧ - градиент бесконтрольно рос
            ! по всем 5000 батчам эпохи, update_weights использовал
            ! ever-growing значение каждый раз.
            dConv_acc = 0.0
            db_conv_acc = 0.0
            dW_h_o_acc = 0.0
            db_h_o_acc = 0.0

            do sample = 1, batch_size

                ! БАГ БЫЛ ЗДЕСЬ: batch * batch_size + sample выходит за
                ! границы массива на последнем батче (60001..60012)
                idx = (batch - 1) * batch_size + sample

                ! БАГ БЫЛ ЗДЕСЬ: y_true не обнулялся - единицы от прошлых
                ! сэмплов накапливались, ломая cross-entropy
                y_true = 0.0
                y_true(train_labels(idx) + 1) = 1.0

                input_layer = train_images(idx, :, :)

                ! === Forward ===
                ! Применяем каждый из K фильтров независимо к одному и
                ! тому же входному изображению
                do k_idx = 1, K
                    hidden_layer_z(k_idx, :, :) = conv2d(input_layer, conv(k_idx, :, :)) + b_conv(k_idx)
                end do
                hidden_layer = leaky_relu(hidden_layer_z)

                output_layer = forward_propagate_step(flatten3(hidden_layer), W_h_o, b_h_o, &
                                                       output_size, K * hidden_h * hidden_w, .false.)

                epoch_loss = epoch_loss + cross_entropy_loss(y_true, output_layer, output_size)

                ! Комбинированный градиент softmax + cross-entropy
                d_out_output = output_layer - y_true

                ! === Backward ===
                ! out -> hidden (полносвязный слой)
                call backward_output_step(flatten3(hidden_layer), W_h_o, d_out_output, &
                                           dW_h_o, db_h_o, d_out_hidden_flat, &
                                           output_size, K * hidden_h * hidden_w)

                ! Разворачиваем градиент обратно в форму тензора (K, 26, 26)
                d_out_hidden = reshape(d_out_hidden_flat, [K, hidden_h, hidden_w])

                ! Домножаем на производную Leaky ReLU (используя hidden_layer_z, ДО активации!)
                d_out_hidden = d_out_hidden * leaky_relu_dx(hidden_layer_z)

                ! hidden -> input: каждый фильтр обучается независимо
                ! (т.к. вход один и тот же для всех K фильтров, а выходы
                ! разных фильтров никак не смешиваются на этом слое)
                do k_idx = 1, K
                    call backward_step_conv(input_layer, conv(k_idx, :, :), d_out_hidden(k_idx, :, :), &
                                             dConv_k, db_conv_k, d_unused)
                    dConv(k_idx, :, :) = dConv_k
                    db_conv(k_idx) = db_conv_k
                end do

                dConv_acc = dConv_acc + dConv / real(batch_size)
                db_conv_acc = db_conv_acc + db_conv / real(batch_size)

                dW_h_o_acc = dW_h_o_acc + dW_h_o / real(batch_size)
                db_h_o_acc = db_h_o_acc + db_h_o / real(batch_size)

            end do

            call update_weights(W_h_o, b_h_o, dW_h_o_acc, db_h_o_acc, &
                                 learning_rate, output_size, K * hidden_h * hidden_w)

            ! Обновляем каждый фильтр отдельно (update_weights принимает
            ! скаляр b, а b_conv(k_idx) - как раз элемент массива, что тоже
            ! допустимо в качестве скалярного фактического аргумента)
            do k_idx = 1, K
                call update_weights(conv(k_idx, :, :), b_conv(k_idx), &
                                     dConv_acc(k_idx, :, :), db_conv_acc(k_idx), &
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

    ! === ПРОВЕРКА НА ТЕСТОВОМ ДАТАСЕТЕ ===
    call get_test_data_matrix(test_images, test_labels, test_dataset_loaded)

    if (.not. test_dataset_loaded) then
        print *, "Не удалось загрузить mnist-in-csv/mnist_test.csv"
        stop
    end if

    correct_count = 0

    do idx = 1, 10000
        input_layer = test_images(idx, :, :)

        do k_idx = 1, K
            hidden_layer_z(k_idx, :, :) = conv2d(input_layer, conv(k_idx, :, :)) + b_conv(k_idx)
        end do
        hidden_layer = leaky_relu(hidden_layer_z)

        output_layer = forward_propagate_step(flatten3(hidden_layer), W_h_o, b_h_o, &
                                               output_size, K * hidden_h * hidden_w, .false.)

        predicted_label = maxloc(output_layer, dim=1) - 1

        if (predicted_label == test_labels(idx)) then
            correct_count = correct_count + 1
        end if
    end do

    print *, ""
    print *, "=== Test accuracy: ", real(correct_count) / 10000.0 * 100.0, "% (", &
             correct_count, "/ 10000) ==="

    ! === Сохранение весов ===
    open(unit=30, file="weights_cnn.bin", access="stream", form="unformatted", &
         status="replace", action="write")
    write(30) conv
    write(30) b_conv
    write(30) W_h_o
    write(30) b_h_o
    close(30)

    print *, "Веса сохранены в weights_cnn.bin"

end program main