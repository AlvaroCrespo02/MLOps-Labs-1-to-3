"""
Main CLI or app entry point
"""

import click
from PIL import Image

from mylib.mylib import predict_class, resize_image, to_grayscale


# We create a group of commands
@click.group()
def cli():
    """Main CLI to process images."""


# We create a command, named predict, which receives an image path and prints the predicted class
@cli.command("predict")
@click.argument("image_path", type=click.Path(exists=True, dir_okay=False))
def predict_cli(image_path):
    """Predict the class of an image (placeholder model).

    Example:
        uv run python cli.py predict photo.jpg
    """

    with Image.open(image_path) as image:
        label = predict_class(image)

    click.echo(click.style(label, fg="green"))


# We create a command, named resize, which receives an image path, a width, a height and an output path
@cli.command("resize")
@click.argument("image_path", type=click.Path(exists=True, dir_okay=False))
@click.argument("width", type=int)
@click.argument("height", type=int)
@click.argument("output_path", type=click.Path(dir_okay=False))
def resize_cli(image_path, width, height, output_path):
    """Resize an image to WIDTH x HEIGHT pixels and save it to OUTPUT_PATH

    Example:
        uv run python cli.py resize photo.jpg 128 128 photo_small.png
    """

    with Image.open(image_path) as image:
        try:
            resized = resize_image(image, width, height)
        except ValueError as error:
            raise click.ClickException(str(error)) from error

    resized.save(output_path)
    click.echo(click.style(f"Saved resized image to {output_path}", fg="green"))


# We create a command, named grayscale, which receives an image path and an output path
@cli.command("grayscale")
@click.argument("image_path", type=click.Path(exists=True, dir_okay=False))
@click.argument("output_path", type=click.Path(dir_okay=False))
def grayscale_cli(image_path, output_path):
    """Convert an image to grayscale and save it to OUTPUT_PATH

    Example:
        uv run python cli.py grayscale photo.jpg photo_gray.png
    """

    with Image.open(image_path) as image:
        gray = to_grayscale(image)

    gray.save(output_path)
    click.echo(click.style(f"Saved grayscale image to {output_path}", fg="green"))


# Main entry point
if __name__ == "__main__":
    # pylint: disable=no-value-for-parameter
    cli()
