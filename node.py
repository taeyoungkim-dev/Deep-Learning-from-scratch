import random
import math
class Node:
    def __init__(self,num_weight,activation_fun,init_method="random",init_bias=0.0):
        #properties
        self.num_weight = num_weight
        self.activation_fun = activation_fun
        self.activation_derivative = activation_fun.derivative
        self.weights = [0.0] * num_weight
        self.inputs = [0.0] * num_weight
        self.bias = init_bias
        self.output = 0.0
        self.z = 0.0 # Before activatoin_fun
        self.delta = 0.0
        self.weight_gradients = [0.0]*num_weight
        self.bias_gradient = 0.0
        self.is_dropped = False
        self.init_method = init_method
        self.init_node()

    def init_node(self):
        #init weights
        if self.init_method == "random":
            #정규분포
            self.weights = [random.gauss(0.0,1.0) for _ in range(self.num_weight)]

        elif self.init_method == "xavier":
            #분산 1/n_in
            std_dev = math.sqrt(1.0/self.num_weight)
            self.weights = [random.gauss(0.0,std_dev) for _ in range(self.num_weight)]
        
        elif self.init_method == "he":
            #분산 2/n_in
            std_dev = math.sqrt(2.0 / self.num_weight)
            self.weights = [random.gauss(0.0, std_dev) for _ in range(self.num_weight)]

        else :
            raise ValueError(f"알 수 없는 초기화 방식입니다: '{self.init_method}'. "
                         f"지원되는 방식: 'random', 'xavier', 'he'")
        


    def forward_propagation(self,inputs):
        #calculate output
        #output = act_fun(w^t*x+b)
        self.inputs = inputs
        self.z = sum([self.weights[i]*self.inputs[i] for i in range(self.num_weight)]) + self.bias
        self.output = self.activation_fun(self.z)
        return self.output


    def backward_propagation(self,downstream_error):
        #TODO
        self.delta = downstream_error * self.activation_derivative(self.z)
        self.bias_gradient = self.delta

    def dropout_node(self):
        #I don't know how to make
        pass

