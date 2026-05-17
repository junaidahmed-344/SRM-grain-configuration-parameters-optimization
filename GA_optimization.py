import numpy as np
import joblib
import random
from Burnback_analysis import burnback_analysis
from sigma_calc import compute_sigma
model = joblib.load('srm_svc_model.pkl')

# Order: [wf, r1, r2, N, eta, epsilon]

Bounds = [(0.4,0.6), (1,2),(1,2),(6,12),(20,60),(0.6,0.95)]
def fitness(params):
    # Evaluates design using physics simulation + SVM supervisor
    _, Ab =  burnback_analysis(params)
    sigma = compute_sigma(Ab)

    # AI supervisor
    pred = model.predict([params])[0]
    penalty = 0.5 if pred == 0 else 0
    return sigma + penalty

def create_individual():
    # basically to generate 1 candidate design within bounds mentioned earlier
    return[
        random.uniform(Bounds[0][0],Bounds[0][1]),
        random.uniform(Bounds[1][0],Bounds[1][1]),
        random.uniform(Bounds[2][0],Bounds[2][1]),
        random.uniform(Bounds[3][0],Bounds[3][1]),
        random.uniform(Bounds[4][0],Bounds[4][1]),
        random.uniform(Bounds[5][0],Bounds[5][1])
    ]

def mutate(ind):
    # randomly modifies 1 gene of the design, takes any of the variables modifies its value
    # ind is basically the list representing 1 candidate design and ind[idx] is specific parameter inside that list

    idx = random.randint(0,5) # select any 1 of the parameter index
    if idx == 3:
        ind[idx] = random.randint(Bounds[idx][0],Bounds[idx][1]) # making sure if it selects N, it selects whole number within bounds
    else:
        change  = (Bounds[idx][1] - Bounds[idx][0])*0.1 # scaling mutation relative to scale of variable
        ind[idx] += random.uniform(-change,change)
        ind[idx] = np.clip(ind[idx], Bounds[idx][0], Bounds[idx][1]) # making sure it stays within bounds

    return ind

def run_optimization(pop_size = 30, gens = 50 ):
    population = [create_individual() for _ in range(pop_size)] # 30 candidate design population

    for gen in range(gens):
        scored_pop = [(fitness(ind),ind) for ind in population] # checking fitness of each candiate design and storing its value as a tuple like [0.3,[1,3,2,4,12,14]]
        scored_pop = sorted(scored_pop,key=lambda x: x[0])  # making sure better designs stay on top/ sorting
        survivors = [ind for [score,ind] in scored_pop[:pop_size//2]] # selection of top 50% designs

        #Reproduction
        new_population = list(survivors) # copy
        while len(new_population) < pop_size:
            parent = random.choice(survivors)
            child =  mutate(list(parent))
            new_population.append(child)
            # mutation of available 50% design slots created due to survivors selection (1 of their gene is mutated)
        population =  new_population

        if gen % 5 == 0: # Print every 5 generations to keep console clean
            print(f"Gen {gen:02d} | Best Sigma+Penalty: {scored_pop[0][0]:.5f}")
    final_scores = [(fitness(ind),ind) for ind in population]
    final_scores = sorted(final_scores, key=lambda x: x[0])
    return final_scores[0][1]


# --- 5. EXECUTION ---
if __name__ == "__main__":
    print("\nStarting Genetic Algorithm Optimization...")
    best_design = run_optimization()
    
    print("\n" + "="*30)
    print("OPTIMAL DESIGN FOUND")
    print("="*30)
    names = ['wf', 'r1', 'r2', 'N', 'eta', 'epsilon']
    for name, val in zip(names, best_design):
        print(f"{name:8}: {val:.4f}")

    _, final_Ab = burnback_analysis(best_design)
    print(f"\nFinal Physics Sigma: {compute_sigma(final_Ab):.6f}")


    











    
    








