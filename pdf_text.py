import pymupdf


class PDFReadError(Exception):
    pass


class PDFPasswordRequired(Exception):
    pass


def extract_pages(content):
    """在解析进程内打开 PDF，向主进程返回普通的页码和文本。"""
    try:
        with pymupdf.open(stream=content, filetype="pdf") as document:
            if document.needs_pass:
                raise PDFPasswordRequired
            return [
                {"page": page_number, "text": page.get_text()}
                for page_number, page in enumerate(document, start=1)
            ]
    except pymupdf.FileDataError as error:
        raise PDFReadError from error
