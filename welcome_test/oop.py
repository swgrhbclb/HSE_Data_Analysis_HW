#!/usr/bin/env python3


class X:
    def __init__(self, *args):
        pass
    @property
    def prop(self):
        return 42

    def fun(self):
        return 43

class Y(X):
    pass


def main():
    x = X(1, 2, 3) # сделайте, чтобы в этом месте не возникало исключение

    assert x.prop == 42 # измените определение функции prop в классе X, чтобы в этом месте не возникало исключение

    y = Y(1, 2, 3)

    assert y.fun() == 43 # измените класс Y, чтобы в этом месте не возникало исключение

if __name__ == '__main__':
    main()
