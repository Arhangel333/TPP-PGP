import random
file = "test.txt"
n = 10

with open(file, "w") as f:
  f.write(str(n))
  f.write("\n")

  for i in range(n):
    for j in range(n):
      f.write(str(random.random()))
      f.write(" ")

    f.write("\n")
  i = 0
  for i in range(n):
    f.write(str(random.random()))
