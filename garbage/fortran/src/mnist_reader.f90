module mnist_reader
    implicit none
contains

    subroutine get_train_data(images, labels, success)
        real, intent(inout) :: images(784, 60000)
        integer, intent(inout) :: labels(60000)
        logical, intent(inout) :: success
        integer :: fd
        logical :: train_exists
        integer :: i

        fd = 10

        inquire(file="mnist-in-csv/mnist_train.csv", exist=train_exists)
        if (.not. train_exists) then
            success = .false.
            return
        end if

        open(fd, file="mnist-in-csv/mnist_train.csv", status="old", action="read")

        ! Пропускаем заголовок (первая строка вида "label,pixel0,pixel1,...")
        read(fd, *)

        do i = 1, 60000
            read(fd, *) labels(i), images(:, i)
        end do

        close(fd)

        ! Нормализация пикселей 0..255 -> 0.0..1.0
        images = images / 255.0

        success = .true.

    end subroutine get_train_data

    subroutine get_test_data(images, labels, success)
        real, intent(out) :: images(784, 10000)
        integer, intent(out) :: labels(10000)
        logical, intent(out) :: success
        integer :: fd
        logical :: test_exists
        integer :: i

        fd = 11

        inquire(file="mnist-in-csv/mnist_test.csv", exist=test_exists)
        if (.not. test_exists) then
            success = .false.
            return
        end if

        open(fd, file="mnist-in-csv/mnist_test.csv", status="old", action="read")

        ! Пропускаем заголовок
        read(fd, *)

        do i = 1, 10000
            read(fd, *) labels(i), images(:, i)
        end do

        close(fd)

        images = images / 255.0

        success = .true.

    end subroutine get_test_data

    subroutine get_train_data_matrix(images, labels, success)
        real, intent(out) :: images(60000, 28, 28) ! 10`000 матриц 28*28
        integer, intent(out) :: labels(60000)
        logical, intent(out) :: success

        real :: flat_pixels(784)
        integer :: fd
        logical :: train_exists
        integer :: i, j

        fd = 11

        inquire(file="mnist-in-csv/mnist_train.csv", exist=train_exists)
        if (.not. train_exists) then
            success = .false.
            return
        end if

        open(fd, file="mnist-in-csv/mnist_train.csv", status="old", action="read")

        ! Пропускаем заголовок
        read(fd, *)

        do i = 1, 60000
        ! ОДИН read на всю строку: label + все 784 пикселя разом
            read(fd, *) labels(i), flat_pixels

            ! Раскладываем плоский вектор 784 в матрицу 28x28
            do j = 1, 28
                images(i, j, :) = flat_pixels((j-1)*28 + 1 : j*28)
            end do
        end do

        close(fd)

        images = images / 255.0

        success = .true.

    end subroutine get_train_data_matrix

    subroutine get_test_data_matrix(images, labels, success)
        real, intent(out) :: images(10000, 28, 28) ! 10`000 матриц 28*28
        integer, intent(out) :: labels(10000)
        logical, intent(out) :: success

        real :: flat_pixels(784)
        integer :: fd
        logical :: train_exists
        integer :: i, j

        fd = 11

        inquire(file="mnist-in-csv/mnist_test.csv", exist=train_exists)
        if (.not. train_exists) then
            success = .false.
            return
        end if

        open(fd, file="mnist-in-csv/mnist_test.csv", status="old", action="read")

        ! Пропускаем заголовок
        read(fd, *)

        do i = 1, 10000
        ! ОДИН read на всю строку: label + все 784 пикселя разом
            read(fd, *) labels(i), flat_pixels

            ! Раскладываем плоский вектор 784 в матрицу 28x28
            do j = 1, 28
                images(i, j, :) = flat_pixels((j-1)*28 + 1 : j*28)
            end do
        end do

        close(fd)

        images = images / 255.0

        success = .true.

    end subroutine get_test_data_matrix

end module mnist_reader