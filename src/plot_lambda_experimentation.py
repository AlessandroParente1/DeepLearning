import matplotlib.pyplot as plt

mean_plddts = [
    88.71274508535862, 
    88.55129298567772, 
    87.44828975200653, 
    84.53201462328434, 
    87.42590592801571,
    88.6361650377512,
    90.39114488661289,
    90.64103505015373,
    91.58796641230583,
    91.93963149189949,
    91.92961519956589,
    91.85792823135853,
    85.73902705707381,
]

lambdas = [0, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 7, 10,]



plt.plot(mean_plddts, lambdas, marker="o")                 # line with a dot at each point
plt.xlabel("Mean pLDDT")
plt.ylabel("Lambda")
plt.title("Mean pLDDT over Guidance Strength")
plt.grid(True)
plt.show()      