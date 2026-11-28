"""Regression model: backbone with a 2 * num_categories output head.

Output layout for category i: [x_i, y_i] in normalised [-1, 1] coordinates,
matching the NVIDIA ``road_following`` notebook.
"""
import torch
import torch.nn as nn
import torchvision.models

OUTPUTS_PER_CATEGORY = 2


def _make_backbone(name, pretrained):
    factory = getattr(torchvision.models, name, None)
    if factory is None:
        raise ValueError("unknown backbone: %s" % name)
    try:  # torchvision >= 0.13
        return factory(weights="DEFAULT" if pretrained else None)
    except TypeError:  # older torchvision (JetPack 4.5 era)
        return factory(pretrained=pretrained)


def build_model(num_outputs, backbone="resnet18", pretrained=False):
    model = _make_backbone(backbone, pretrained)

    if hasattr(model, "fc"):              # resnet
        model.fc = nn.Linear(model.fc.in_features, num_outputs)
    elif hasattr(model, "classifier"):
        classifier = model.classifier
        if isinstance(classifier, nn.Linear):          # densenet
            model.classifier = nn.Linear(classifier.in_features, num_outputs)
        elif isinstance(classifier, nn.Sequential):    # alexnet / vgg / squeezenet
            last = classifier[-1]
            if isinstance(last, nn.Conv2d):            # squeezenet (new torchvision)
                classifier[-1] = nn.Conv2d(last.in_channels, num_outputs,
                                           kernel_size=1)
                model.num_classes = num_outputs
            else:
                classifier[-1] = nn.Linear(last.in_features, num_outputs)
        elif isinstance(classifier, nn.ModuleList):    # squeezenet (old torchvision)
            classifier[1] = nn.Conv2d(512, num_outputs, kernel_size=1)
            model.num_classes = num_outputs
        else:
            raise ValueError("unsupported classifier type: %s" % type(classifier))
    else:
        raise ValueError("model %s has no supported head" % backbone)

    return model
