#!/usr/bin/env python3

"""Прочтите файл cp1251.txt в кодировке cp1251. Создайте новый файл utf8.txt
в кодировке utf-8, в котором строки идут в обратном порядке.
"""
with open('cp1251.txt', 'r', encoding='cp1251') as file:
    lines = file.readlines()
lines.reverse()
with open('utf8.txt', 'w', encoding='utf-8') as file:
    file.writelines(lines)
