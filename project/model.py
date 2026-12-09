'''
pretty much the main.py file where we describe the model for doing registration. 
This file DOES NOT ACTUALLY TRAIN OR DO REGISTATION, just used for two things:
how many unets do we use and
which registration network and loss function do we use. 
We're pretty much just reusing functions from ICON
If you want to see source code of anything, do this in terminal:
python -c "import inspect, icon_registration as icon; print(inspect.getsource(icon.TwoStepRegistration))"
or
python -c "import inspect, icon_registration as icon; print(inspect.getsource(icon.FunctionFromVectorField))"
gives
class FunctionFromVectorField(RegistrationModule):
    """
    Wrap an inner neural network 'net' that returns a tensor of displacements
    [B x N x H x W (x D)], into a RegistrationModule that returns a function that
    transforms a tensor of coordinates
    """

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, image_A, image_B):
        tensor_of_displacements = self.net(image_A, image_B)
        displacement_field = self.as_function(tensor_of_displacements)

        def transform(coordinates):
            if hasattr(coordinates, "isIdentity") and coordinates.shape == tensor_of_displacements.shape:
                return coordinates + tensor_of_displacements
            return coordinates + displacement_field(coordinates)

        return transform
TO get where a file is,
python -c "import inspect, icon_registration as icon; print(inspect.getfile(icon.FunctionFromVectorField)); print(inspect.getsourcelines(icon.FunctionFromVectorField)[1])"
or
python -c "import icon_registration; print(icon_registration.__file__)"
run with
python model.py
all it does is tell us how many parameters we have in the network (19 million default)
'''
import torch
import icon_registration as icon
from icon_registration import networks, losses


'''
Using ICON's existing tallUNet2 which can be used for 2 dimensions. This is used to predict a displacement vector field
FunctionFromVectorField 
'''
def make_registration():
    return icon.FunctionFromVectorField(
        networks.tallUNet2(dimension=2)
    )


def make_model(height=100, width=76, stages=4):

    registration = make_registration()

    # Add progressively higher-resolution networks.
    for _ in range(min(stages, 3) - 1):

        registration = icon.TwoStepRegistration(
            icon.DownsampleRegistration(
                registration,
                dimension=2
            ),
            make_registration()
        )

    # Additional full-resolution refinement.
    if stages == 4:
        registration = icon.TwoStepRegistration(
            registration,
            make_registration()
        )

    model = losses.GradientICONSparse(
        registration,
        icon.LNCC(sigma=5),
        lmbda=1.5
    )

    model.assign_identity_map(
        [1, 1, height, width]
    )

    return model


if __name__ == "__main__":

    model = make_model(stages=4).cuda()

    parameters = sum(
        p.numel() for p in model.parameters()
    )

    print("Parameters:", parameters)
